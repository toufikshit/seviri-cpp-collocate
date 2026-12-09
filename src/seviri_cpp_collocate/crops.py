"""Site-window crops of CM SAF SEVIRI level-2 scenes (CPP, CTX): keep what the sites need, drop the full disk.

One crop file (``*.crop.h5``, HDF5) holds every scene of one source TAR. For each scene it keeps a window of
``2*half+1`` x ``2*half+1`` native pixels around every site, for every full-disk variable, with the stored (packed)
integers and all variable attributes unchanged, plus the scene's global attributes, time and scalar variables.
Navigation (``projection``, ``x``, ``y``) is stored once per grid. Each scene also records where it came from: TAR,
member name, size and SHA-256 of the original NetCDF file, so the exact file can be ordered again and checked.

Layout::

    /                       attrs: scc_format, product, half, scc_version, source_tar, source_order
    /sites/{site_id,latitude,longitude}
    /grids/<sig>/{projection,x,y,win_row0,win_col0}     window origin per site (centre = origin + half)
    /scenes/<member basename>/                          attrs: original global attrs + scc_* source/digest attrs
        <var>(site, 2h+1, 2h+1)                         every (1, ny, nx) variable of the scene, cropped
        time, record_status, subsatellite_lon, ...      small variables, copied as they are

A crop scene is opened with :class:`CropScene` (same interface as :class:`~.satellite.product_reader.Scene`), so
the extraction and the parallax correction run on crops unchanged: give scene paths as
``<crop file>/<member basename>`` (see :func:`crop_scene_paths`) and CTX crops as cloud-top source
(:class:`CropCTH`). A pixel outside every window reads as missing and is counted in ``CropScene.n_uncovered``.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ._version import __version__
from .cmsaf.tar_index import parse_scene_name, walk_tar
from .cmsaf.sources import local_source
from .satellite.parallax import MissingCTHError
from .satellite.product_reader import GLOBAL_KEYS, SCALAR_VARS, Scene, _a, _attrs, classify_variable, decode
from .satellite.projection import GeosGrid

SUFFIX = ".crop.h5"
FORMAT = "scc-crop-1"
SKIP_ATTRS = ("DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME", "_Netcdf4Dimid", "_Netcdf4Coordinates")
SMALL = 100_000   # non-grid datasets up to this many elements are copied as they are


def _copy_attrs(src) -> dict:
    return {k: v for k, v in src.attrs.items() if k not in SKIP_ATTRS}


def _set_attrs(dst, attrs: dict):
    for k, v in attrs.items():
        try:
            dst.attrs[k] = v
        except (TypeError, ValueError):
            dst.attrs[k] = str(_a(v))


def site_windows(grid: GeosGrid, lat, lon, half: int):
    """Window origin (row0, col0) per site: native pixel minus ``half``; -1 for sites not seen on the disk."""
    x, y, vis = grid.forward(np.asarray(lat, float), np.asarray(lon, float), 0.0)
    row, col, inside = grid.angles_to_pixel(x, y)
    ok = np.asarray(vis & inside)
    r0 = np.where(ok, np.asarray(row) - half, -1).astype(np.int32)
    c0 = np.where(ok, np.asarray(col) - half, -1).astype(np.int32)
    return r0, c0, ok


def _crop(arr2d: np.ndarray, r0, c0, ok, n: int, pad):
    """Windows (site, n, n) out of a full 2-D array; parts outside the array and unseen sites get ``pad``."""
    ny, nx = arr2d.shape
    out = np.full((len(r0), n, n), pad, dtype=arr2d.dtype)
    for i in np.flatnonzero(ok):
        a0, b0 = max(r0[i], 0), max(c0[i], 0)
        a1, b1 = min(r0[i] + n, ny), min(c0[i] + n, nx)
        if a1 > a0 and b1 > b0:
            out[i, a0 - r0[i]:a1 - r0[i], b0 - c0[i]:b1 - c0[i]] = arr2d[a0:a1, b0:b1]
    return out


def _digest(arrays: dict) -> str:
    h = hashlib.sha1()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def crop_file(path, lat, lon, half: int = 20) -> dict:
    """Crop one scene file. Returns everything needed to write it (arrays, attributes, navigation, digest)."""
    import h5py
    n = 2 * half + 1
    with h5py.File(path, "r") as h:
        if "projection" not in h or "x" not in h or "y" not in h:
            raise ValueError(f"{Path(path).name}: projection/x/y missing")
        proj = dict(value=h["projection"][()], attrs=_copy_attrs(h["projection"]))
        x, y = h["x"][:], h["y"][:]
        grid = GeosGrid.from_attrs(_attrs(h["projection"]), x, y)
        r0, c0, ok = site_windows(grid, lat, lon, half)
        crops, small, skipped = {}, {}, []
        for k, d in h.items():
            if k in ("projection", "x", "y"):
                continue
            if isinstance(d, h5py.Dataset) and d.ndim == 3 and d.shape[0] == 1 and d.shape[1:] == grid.shape:
                fill = d.attrs.get("_FillValue")
                pad = np.ravel(fill)[0] if fill is not None else 0
                crops[k] = dict(data=_crop(d[0], r0, c0, ok, n, pad), attrs=_copy_attrs(d), shape=d.shape,
                                pad=pad)
            elif isinstance(d, h5py.Dataset) and d.size <= SMALL:
                small[k] = dict(data=d[()], attrs=_copy_attrs(d))
            else:
                skipped.append(k)
        return dict(attrs=_copy_attrs(h), grid_sig=grid.signature, proj=proj, x=x, y=y, r0=r0, c0=c0,
                    crops=crops, small=small, skipped=skipped,
                    digest=_digest({k: v["data"] for k, v in crops.items()}))


def _sha256(path, block=8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def _crop_member(job):
    """Worker: copy one member out of the TAR (verified), hash it, crop it, delete the copy."""
    from .cmsaf.download import extract_members_from_tar
    tar, member, scratch, lat, lon, half = job
    d = Path(scratch) / f"m{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    p = extract_members_from_tar(Path(tar), d, [member])
    if len(p) != 1:
        raise ValueError(f"{member}: not extracted")
    p = p[0]
    try:
        r = crop_file(p, lat, lon, half)
        r.update(member=member, basename=p.name, size=p.stat().st_size, sha256=_sha256(p))
        return r
    finally:
        p.unlink(missing_ok=True)


def _write_scene(f, r: dict, half: int, comp: dict):
    if f"grids/{r['grid_sig']}" not in f:
        g = f.create_group(f"grids/{r['grid_sig']}")
        pr = g.create_dataset("projection", data=r["proj"]["value"])
        _set_attrs(pr, r["proj"]["attrs"])
        g.create_dataset("x", data=r["x"])
        g.create_dataset("y", data=r["y"])
        g.create_dataset("win_row0", data=r["r0"])
        g.create_dataset("win_col0", data=r["c0"])
    s = f.create_group(f"scenes/{r['basename']}")
    _set_attrs(s, r["attrs"])
    s.attrs.update(scc_grid=r["grid_sig"], scc_member=r["member"], scc_size=int(r["size"]),
                   scc_sha256=r["sha256"], scc_digest=r["digest"], scc_skipped=",".join(r["skipped"]))
    for k, v in r["crops"].items():
        ds = s.create_dataset(k, data=v["data"], chunks=v["data"].shape, **comp)
        _set_attrs(ds, v["attrs"])
        ds.attrs["scc_orig_shape"] = np.asarray(v["shape"], np.int64)
        ds.attrs["scc_pad"] = v["pad"]
    for k, v in r["small"].items():
        ds = s.create_dataset(k, data=v["data"])
        _set_attrs(ds, v["attrs"])


def crop_tar(tar_path, out_file, points: pd.DataFrame, half: int = 20, scratch=None, workers: int | None = None,
             order: str = "", log=print) -> pd.DataFrame:
    """Crop every scene of one TAR into ``out_file`` (written as ``.part``, checked, then renamed).

    Returns the scene manifest (one row per scene). An existing, checked ``out_file`` is not redone.
    """
    import h5py
    tar_path, out_file = Path(tar_path), Path(out_file)
    if out_file.exists():
        return crop_manifest(out_file)
    members = [m for m in walk_tar(local_source(tar_path)) if m.basename.endswith(".nc") and parse_scene_name(m.basename)]
    if not members:
        raise ValueError(f"{tar_path.name}: no scene members")
    scratch = Path(scratch or out_file.parent / "_crop_scratch")
    lat, lon = points.latitude.to_numpy(float), points.longitude.to_numpy(float)
    jobs = [(str(tar_path), m.name, str(scratch / tar_path.stem), lat, lon, half) for m in members]
    part = out_file.with_name(out_file.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    comp = dict(compression="gzip", compression_opts=4, shuffle=True)
    t0 = time.time()
    prod = {parse_scene_name(m.basename)["product"] for m in members}
    with h5py.File(part, "w") as f:
        f.attrs.update(scc_format=FORMAT, half=int(half), scc_version=__version__, source_tar=tar_path.name,
                       source_order=order, product=",".join(sorted(prod)))
        g = f.create_group("sites")
        g.create_dataset("site_id", data=points.site_id.astype(str).to_numpy().astype(object),
                         dtype=h5py.string_dtype())
        g.create_dataset("latitude", data=lat)
        g.create_dataset("longitude", data=lon)
        f.create_group("scenes")
        nw = max(1, min(len(jobs), workers or os.cpu_count() or 1))
        if nw == 1:
            for j in jobs:
                _write_scene(f, _crop_member(j), half, comp)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
            with ProcessPoolExecutor(nw, mp_context=ctx) as ex:
                for r in ex.map(_crop_member, jobs):
                    _write_scene(f, r, half, comp)
    shutil.rmtree(scratch / tar_path.stem, ignore_errors=True)
    bad = verify_crop_file(part)
    if bad:
        raise ValueError(f"{part.name}: {len(bad)} scenes differ after writing ({bad[:3]})")
    os.replace(part, out_file)
    man = crop_manifest(out_file)
    if log:
        log(f"{tar_path.name}: {len(man)} scenes cropped and checked in {time.time() - t0:.0f} s "
            f"({tar_path.stat().st_size / 2**30:.2f} GiB -> {out_file.stat().st_size / 2**20:.1f} MiB)")
    return man


def verify_crop_file(path) -> list:
    """Scenes whose stored windows no longer match the digest taken from the original file (empty = all good)."""
    import h5py
    bad = []
    with h5py.File(path, "r") as f:
        for name, s in f["scenes"].items():
            arrays = {k: d[()] for k, d in s.items() if isinstance(d, h5py.Dataset) and "scc_orig_shape" in d.attrs}
            if _digest(arrays) != s.attrs["scc_digest"]:
                bad.append(name)
    return bad


def crop_manifest(path) -> pd.DataFrame:
    """One row per scene: source TAR/order, member, size, SHA-256, product, nominal time, version, crop digest."""
    import h5py
    rows = []
    with h5py.File(path, "r") as f:
        tar, order = _a(f.attrs.get("source_tar", "")), _a(f.attrs.get("source_order", ""))
        for name, s in f["scenes"].items():
            info = parse_scene_name(name) or {}
            rows.append(dict(crop_file=Path(path).name, source_order=order, source_tar=tar,
                             member=_a(s.attrs["scc_member"]), scene=name, product=info.get("product"),
                             nominal_time=info.get("nominal_time"), size_bytes=int(s.attrs["scc_size"]),
                             sha256=_a(s.attrs["scc_sha256"]), product_version=_a(s.attrs.get("product_version", "")),
                             crop_digest=_a(s.attrs["scc_digest"]),
                             n_vars=sum(1 for d in s.values() if "scc_orig_shape" in d.attrs)))
    return pd.DataFrame(rows)


def crop_scene_paths(crop_files) -> list[str]:
    """Scene paths ``<crop file>/<scene>`` for :func:`seviri_cpp_collocate.extract` and the parallax pipeline."""
    import h5py
    out = []
    for p in crop_files:
        with h5py.File(p, "r") as f:
            out += [str(Path(p) / n) for n in f["scenes"]]
    return sorted(out, key=lambda s: Path(s).name)


def is_crop_scene_path(path) -> bool:
    p = Path(path)
    return p.parent.name.endswith(SUFFIX) and not p.exists()


class CropScene(Scene):
    """A scene read from a crop file; same interface as :class:`Scene` for every pixel inside a site window."""

    def __init__(self, crop_path, scene: str, name: str | None = None):  # noqa: D107 - no Scene.__init__ call
        import h5py
        self._src = None
        self.name = name or scene
        self.h5 = h5py.File(crop_path, "r")
        s = self.h5["scenes"][scene]
        self._grp = s
        self.attrs = {k: _a(v) for k, v in s.attrs.items() if k in GLOBAL_KEYS or k.startswith("CMSAF_")}
        g = self.h5["grids"][_a(s.attrs["scc_grid"])]
        self.grid = GeosGrid.from_attrs(_attrs(g["projection"]), g["x"][:], g["y"][:])
        self.half = int(self.h5.attrs["half"])
        self.n = 2 * self.half + 1
        self.row0, self.col0 = g["win_row0"][:].astype(np.int64), g["win_col0"][:].astype(np.int64)
        self.scalars = {}
        for v in SCALAR_VARS:
            if v in s:
                val = np.ravel(s[v][()])
                self.scalars[v] = val[0].item() if val.size else None
        tattrs = _attrs(s["time"]) if "time" in s else {}
        self.time_units = str(tattrs.get("units", ""))
        self.time_value = float(np.ravel(s["time"][()])[0]) if "time" in s else np.nan
        self.nominal_time = self._nominal_time()
        self.variables = {}
        for k, d in s.items():
            if "scc_orig_shape" in d.attrs:
                vi = classify_variable(k, d.dtype, _attrs(d))
                vi.shape = tuple(int(x) for x in d.attrs["scc_orig_shape"])
                self.variables[k] = vi
        self._cache = {}
        self.n_uncovered = 0

    def _window_of(self, rows, cols):
        seen = self.row0 >= 0
        inside = (seen[None, :] & (rows[:, None] >= self.row0[None, :]) & (rows[:, None] < self.row0[None, :] + self.n)
                  & (cols[:, None] >= self.col0[None, :]) & (cols[:, None] < self.col0[None, :] + self.n))
        j = np.argmax(inside, 1)
        return j, inside.any(1)

    def read_pixels(self, variables, rows, cols, method: str = "bbox") -> dict:
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        self.require(variables)
        j, has = self._window_of(rows, cols) if rows.size else (np.zeros(0, int), np.zeros(0, bool))
        self.n_uncovered += int((~has).sum())
        lr = np.where(has, rows - self.row0[j], 0)
        lc = np.where(has, cols - self.col0[j], 0)
        out = {}
        for v in variables:
            if v not in self._cache:
                self._cache[v] = self._grp[v][()]
            a = self._cache[v]
            info = self.variables[v]
            raw = a[j, lr, lc] if rows.size else np.zeros(0, a.dtype)
            if info.fill is not None:
                raw = np.where(has, raw, np.asarray(info.fill).astype(a.dtype))
            vals, ok = decode(info, raw)
            ok = ok & has
            if info.kind == "continuous":
                vals = np.where(has, vals, np.nan)
            out[v] = (vals, ok)
        return out

    def read_full(self, variable: str) -> np.ndarray:
        raise NotImplementedError("a crop scene holds site windows only")


class CropCTH:
    """Cloud-top height from CTX crop files, matched to CPP scenes by nominal time (cf. ``CTHDirectory``)."""

    UNITS_TO_M = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "km": 1000.0, "kilometer": 1000.0}

    def __init__(self, crop_files, variable: str = "cth", reference: str = "sea_level"):
        self.variable = variable
        self.reference = reference
        self.index = {}
        for p in crop_scene_paths(crop_files):
            info = parse_scene_name(Path(p).name)
            if info and info["product"].upper().startswith("CTX"):
                self.index[np.datetime64(info["nominal_time"], "s")] = p
        self.description = f"CTX crop files ({len(self.index)} scenes, variable {variable}, reference {reference})"

    def for_scene(self, scene: Scene):
        p = self.index.get(scene.nominal_time)
        if p is None:
            raise MissingCTHError(f"no {self.variable} crop for {scene.nominal_time}")
        ctx = CropScene(Path(p).parent, Path(p).name)
        if ctx.grid.signature != scene.grid.signature:
            ctx.close()
            raise MissingCTHError(f"{Path(p).name}: navigation differs from {scene.name}")
        if self.variable not in ctx.variables:
            ctx.close()
            raise MissingCTHError(f"{Path(p).name}: variable {self.variable!r} missing")
        units = str(ctx.variables[self.variable].attrs.get("units", "")).strip().lower()
        if units not in self.UNITS_TO_M:
            ctx.close()
            raise MissingCTHError(f"{Path(p).name}: {self.variable} has unsupported units {units!r}")
        fac = self.UNITS_TO_M[units]

        def lookup(rows, cols):
            v, ok = ctx.read_pixels([self.variable], rows, cols)[self.variable]
            return np.where(ok, v * fac, np.nan)
        return lookup, dict(cth_file=Path(p).name, cth_variable=self.variable, cth_units=units,
                            cth_reference=self.reference), ctx
