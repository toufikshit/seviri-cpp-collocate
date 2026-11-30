"""Public API: :func:`download`, :func:`extract`, :func:`plot` (+ :func:`inspect`, :func:`validate`)."""
from __future__ import annotations

import glob as _glob
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .cmsaf import auth, download as dl, orders
from .extraction import engine
from .extraction.cth import CTHDirectory
from .extraction.run import run
from .extraction.targets import cmls_frame, points_frame, read_cmls_csv, read_points_csv
from .satellite.product_reader import DEFAULT_VARIABLES, Scene

GiB = 2 ** 30


# =================================================================================================== download
def download(order_id: str, dest, start=None, end=None, user: str | None = None, password: str | None = None,
             mode: str = "auto", workers: int = 8, max_bytes: float = 5 * GiB, confirm_large: bool = False,
             inventory_only: bool = False, md5_file=None, base_url: str = orders.DEFAULT_BASE, log=print) -> pd.DataFrame:
    """Fetch the scenes of a CM SAF order (all, or those with nominal time in [start, end]).

    Credentials: ``user``/``password`` arguments, else env ``CMSAF_USER``/``CMSAF_PASSWORD``, else netrc.
    ``mode``: 'auto' (selected members over HTTP ranges when the server supports them, otherwise whole TARs),
    'members', or 'tar' (whole TARs, MD5 recorded/compared, members extracted and verified).
    Transfers above ``max_bytes`` (default 5 GiB) stop with :class:`TransferTooLarge` unless ``confirm_large``.
    Returns the manifest rows of verified files (scene NetCDF files land in ``dest/scenes``).
    """
    dest = Path(dest)
    src = auth.credential_source(user, password)
    if src == "none":
        raise PermissionError("no CM SAF credentials: set CMSAF_USER/CMSAF_PASSWORD, pass user/password, or add a "
                              "'machine cmsaf.dwd.de' entry to your netrc file")
    s = auth.make_session(user, password)
    inv_dir = dest / "inventory"
    inv = orders.load_inventory(inv_dir, order_id)
    if inv is None:
        log(f"listing {order_id} (credentials from {src}) ...")
        tars = orders.list_order(order_id, s, base_url)
        mem = orders.member_inventory(order_id, tars, s, base=base_url)
        summary = orders.save_inventory(inv_dir, order_id, tars, mem)
        log(json.dumps(summary, default=str))
    else:
        tars, mem = inv
    if inventory_only:
        return mem
    sel = mem.dropna(subset=["nominal_time"])
    if start is not None:
        sel = sel[sel.nominal_time >= pd.Timestamp(start)]
    if end is not None:
        if len(str(end)) <= 10:  # a date: the whole day is included
            sel = sel[sel.nominal_time < pd.Timestamp(end) + pd.Timedelta(days=1)]
        else:
            sel = sel[sel.nominal_time <= pd.Timestamp(end)]
    if sel.empty:
        raise ValueError("no scenes in the requested period")
    ranged = bool(tars.range_supported.all())
    if mode == "auto":
        mode = "members" if ranged else "tar"
    if mode == "members" and not ranged:
        raise IOError("the server does not support byte ranges; use mode='tar'")
    if mode == "members":
        planned = float(sel.size_bytes.sum())
    else:
        planned = float(tars[tars.tar.isin(sel.tar.unique())].size_bytes.sum())
    free = dl.free_bytes(dest)
    msg = (f"{order_id}: {len(sel)} scenes, mode={mode}, planned transfer {planned / GiB:.2f} GiB, "
           f"free disk {free / GiB:.1f} GiB")
    log(msg)
    if planned > max_bytes and not confirm_large:
        raise dl.TransferTooLarge(msg + f" > limit {max_bytes / GiB:.1f} GiB: re-run with confirm_large=True "
                                  "(CLI: --yes-large)")
    if planned + GiB > free:
        raise OSError(msg + ": not enough free disk space")
    scenes_dir = dest / "scenes"
    url = orders.order_url(order_id, base_url)
    if mode == "members":
        done = [0]

        def prog(i, n):
            if i % 10 == 0 or i == n:
                log(f"  {i}/{n} members")
            done[0] = i
        dl.fetch_members(url, sel, scenes_dir, s, workers=workers, progress=prog)
    else:
        md5s = {}
        if md5_file:
            from .cmsaf.integrity import read_md5_list
            md5s = read_md5_list(md5_file)
        tar_dir = dest / "tars"
        for t in sorted(sel.tar.unique()):
            rec = dl.download_tar(s, url + t, tar_dir, workers=workers, md5_official=md5s.get(t))
            log(f"  {t}: {rec['status']} md5={rec['md5']}")
            if rec["status"] != "ok":
                raise IOError(f"{t}: {rec['status']}")
            names = set(sel[sel.tar == t].member)
            paths = dl.extract_members_from_tar(tar_dir / t, scenes_dir, list(names))
            from .cmsaf.integrity import sha256_file
            dl.append_manifest(scenes_dir, [dict(file=p.name, kind="member", tar=t, member=p.name,
                                                 size_bytes=p.stat().st_size, sha256=sha256_file(p),
                                                 method="extracted_from_verified_tar", status="ok",
                                                 retrieved_utc=dl._now()) for p in paths])
    man = dl.read_manifest(scenes_dir)
    ok = man[(man.status == "ok") & man.file.isin([Path(m).name for m in sel.member])].drop_duplicates("file", keep="last")
    failed = set(Path(m).name for m in sel.member) - set(ok.file)
    if failed:
        log(f"WARNING: {len(failed)} scene(s) not verified: {sorted(failed)[:5]} ...")
    return ok.reset_index(drop=True)


# =================================================================================================== extract
def _scene_list(scenes) -> list[str]:
    if isinstance(scenes, (str, Path)):
        p = Path(scenes)
        if p.is_dir():
            return sorted(str(x) for x in p.glob("*.nc"))
        return sorted(_glob.glob(str(scenes)))
    return [str(x) for x in scenes]


def _targets(points, cmls):
    P = C = None
    if points is not None:
        P = read_points_csv(points) if isinstance(points, (str, Path)) else points_frame(pd.DataFrame(points))
    if cmls is not None:
        C = read_cmls_csv(cmls) if isinstance(cmls, (str, Path)) else cmls_frame(pd.DataFrame(cmls))
    return P, C


def extract(scenes, out_dir, points=None, cmls=None, parallax: str = "none", cth_dir=None, cth_source=None,
            variables=DEFAULT_VARIABLES, neighbourhood: bool = False, profile: bool = False, workers="auto",
            resume: bool = True, log=print, assemble: bool = True, **options) -> dict:
    """Extract CPP values at point sites and/or along CML paths from many scenes.

    scenes : directory, glob pattern or list of CM SAF CPP NetCDF files.
    points : CSV path or table with ``site_id, latitude, longitude[, altitude_m]``.
    cmls   : CSV path or table with ``link_id, latitude_a, longitude_a, latitude_b, longitude_b`` (+ optional cols).
    parallax : 'none' (native pixels), 'cth' (CTH-based correction; needs ``cth_dir`` with CM SAF CTX files or a
               ``cth_source``), 'sensitivity' (pixels/classes for prescribed cloud-top heights; no CTH needed).
    Writes ``points.nc`` / ``cmls.nc`` (and ``cml_profiles.parquet`` with ``profile=True``; ``.csv.gz`` when no
    parquet engine is installed) into ``out_dir``.
    ``assemble=False`` writes only the per-scene parts (``parts/``) and leaves existing outputs untouched.
    Other keyword ``options`` set :class:`~seviri_cpp_collocate.extraction.engine.ExtractConfig` fields.
    """
    if parallax not in ("none", "cth", "sensitivity"):
        raise ValueError("parallax must be 'none', 'cth' or 'sensitivity'")
    P, C = _targets(points, cmls)
    cfg = engine.ExtractConfig(variables=tuple(variables), parallax=parallax, neighbourhood=neighbourhood,
                               cml_profile=profile, **options)
    src = cth_source
    if src is None and cth_dir is not None:
        src = CTHDirectory(cth_dir, reference=cfg.cth_reference)
    return run(_scene_list(scenes), out_dir, P, C, cfg, src, workers, resume, log, assemble=assemble)


# =================================================================================================== inspect
def inspect(scene_path) -> dict:
    """Audit one scene: global metadata, projection, scalars, and every gridded variable's encoding."""
    with Scene(scene_path) as s:
        rows = []
        for n, v in s.variables.items():
            rows.append(dict(variable=n, kind=v.kind, dtype=v.dtype, units=v.attrs.get("units"),
                             fill=v.fill, scale=v.scale, offset=v.offset, valid_range=v.valid_range,
                             long_name=v.attrs.get("long_name"), flags=v.flags or None,
                             chunks=s.h5[n].chunks, compression=s.h5[n].compression))
        g = s.grid
        rep = dict(file=s.name, nominal_time=str(s.nominal_time), attrs=s.attrs, scalars=s.scalars,
                   platform=s.platform_id, projection=dict(a=g.a, b=g.b, h=g.h, lon0=g.lon0, sweep=g.sweep,
                                                           dx_rad=g.dx, dy_rad=g.dy, shape=g.shape, proj4=g.proj4),
                   variables=rows, has_cph_ext="cph_ext" in s.variables,
                   has_cth=any(k in s.variables for k in ("cth", "ctth_alti", "cth_corr")))
        if "cph_ext" in s.variables:
            from .satellite.cloud_classes import check_cph_ext_attrs
            check_cph_ext_attrs(s.variables["cph_ext"].attrs, s.name)
            rep["cph_ext_flags"] = s.variables["cph_ext"].flags
    return rep


# =================================================================================================== validate
def validate(scene_path, aux_file=None, n_random: int = 2000, seed: int = 0) -> dict:
    """Quick validation of one scene: navigation vs PROJ, round trip, aux geolocation (if given), class audit."""
    from pyproj import Geod, Transformer
    rep = {}
    with Scene(scene_path) as s:
        g = s.grid
        rng = np.random.default_rng(seed)
        r = rng.integers(0, g.shape[0], n_random)
        c = rng.integers(0, g.shape[1], n_random)
        lat, lon = g.pixel_center(r, c)
        ok = np.isfinite(lat)
        T = Transformer.from_crs("EPSG:4326", g.proj4, always_xy=True)
        px, py = T.transform(lon[ok], lat[ok])
        rep["proj_max_abs_angle_diff_rad"] = float(max(np.max(np.abs(px / g.h - g.x[c[ok]])), np.max(np.abs(py / g.h - g.y[r[ok]]))))
        rr, cc, vv = g.latlon_to_pixel(lat[ok], lon[ok])
        rep["roundtrip_pixel_mismatches"] = int(((rr != r[ok]) | (cc != c[ok])).sum())
        rep["n_on_disk_checked"] = int(ok.sum())
        if aux_file:
            import h5py
            gi = int(s.scalars.get("georef_offset_corrected", 1))
            with h5py.File(aux_file, "r") as A:
                order = np.lexsort((c, r))
                alat = np.array([A["lat"][gi, r[i], c[i]] for i in order])
                alon = np.array([A["lon"][gi, r[i], c[i]] for i in order])
            la, lo = lat[order], lon[order]
            fa = alat == -9999
            rep["aux_offdisk_mask_agreement"] = float((fa == ~np.isfinite(la)).mean())
            m = ~fa & np.isfinite(la)
            _, _, d = Geod(a=g.a, b=g.b).inv(lo[m], la[m], alon[m], alat[m])
            rep["aux_geolocation_max_m"] = float(np.max(d))
            rep["aux_geolocation_median_m"] = float(np.median(d))
            rep["aux_n"] = int(m.sum())
        if "cph_ext" in s.variables:
            ce = s.read_full("cph_ext")
            u, k = np.unique(ce, return_counts=True)
            rep["cph_ext_counts"] = {int(a): int(b) for a, b in zip(u, k)}
            rep["cph_ext_unexpected_codes"] = sorted(set(int(a) for a in u) - {-1, 0, 3, 4, 6, 7, 8, 9})
            if "cph" in s.variables:
                from .satellite.cloud_classes import CPH_EXT_TO_CPH
                cp = s.read_full("cph")
                bad = 0
                for a, b in CPH_EXT_TO_CPH.items():
                    bad += int(((ce == a) & (cp != b)).sum())
                bad += int(((ce == -1) != (cp == -1)).sum())
                rep["cph_ext_vs_cph_inconsistent_pixels"] = bad
    return rep


# =================================================================================================== plot
def plot(result_or_file, scene=None, out=None, time=None, kind=None, **kw):
    """Map a collocation result with its pixels; see :func:`seviri_cpp_collocate.plotting.plot_map`."""
    from .plotting import plot_map
    return plot_map(result_or_file, scene=scene, out=out, time=time, kind=kind, **kw)


def clean_partial(dest) -> int:
    """Remove this package's unverified ``*.part`` files in ``dest`` (never touches verified files)."""
    n = 0
    for p in Path(dest).rglob("*.part"):
        p.unlink()
        n += 1
    _ = shutil
    return n
