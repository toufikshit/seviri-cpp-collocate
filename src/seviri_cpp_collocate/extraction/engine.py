"""Scene-parallel extraction engine: each scene is opened once and all targets are served from one read.

Per scene
1. navigation plan (cached per grid signature): native pixel of every sample (vectorised forward projection);
2. parallax (mode ``cth``: inversion with that scene's CTH and satellite position; ``sensitivity``: pixels for
   prescribed heights; ``none``: native pixels);
3. one read of every requested variable at the union of needed pixels;
4. per-sample values -> point records / CML aggregates (vectorised with ``np.add.at``).

Scenes run in a process pool sized from the detected CPU count and available memory.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from ..satellite import parallax as PX
from ..satellite.cloud_classes import CPH_EXT_VALID
from ..satellite.product_reader import DEFAULT_VARIABLES, Scene, open_scene
from ..satellite.scan_time import interval_start, scan_offset_seconds
from .targets import Samples

CATEGORICAL = ("cph_ext", "cph")
NBR_OFFSETS = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)])


@dataclass
class ExtractConfig:
    variables: tuple = DEFAULT_VARIABLES
    parallax: str = "none"                    # 'none' | 'cth' | 'sensitivity'
    cth_reference: str = "sea_level"
    cth_perturbation_m: float = 1000.0        # +/- CTH perturbation for the stability check (cth mode)
    sensitivity_heights_m: tuple = (0.0, 1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0, 12000.0, 14000.0)
    max_cloud_height_m: float = 20000.0
    height_step_m: float = 250.0
    neighbourhood: bool = False               # 3x3 sensitivity for points / CML midpoints
    cml_profile: bool = False                 # per-pixel path profile (long table)
    nearest_valid_radius: int = 2             # pixels; CML 'nearest_valid' strategy around the midpoint
    samples_per_pixel: float = 20.0           # CML sampling density relative to the local pixel spacing
    interval_minutes: int = 15
    interval_origin: str = "1970-01-01T00:00:00"
    read_method: str = "bbox"
    extra: dict = field(default_factory=dict)

    def digest(self) -> str:
        d = asdict(self)
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------------------------- per-process state
_STATE: dict = {}


def init_worker(state: dict):
    """Process-pool initializer: targets and config are shipped once per worker, not once per scene."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _STATE.clear()
    _STATE.update(state)
    _STATE["plans"] = {}


def _plan(scene: Scene, key: str, s: Samples) -> dict:
    cache = _STATE.setdefault("plans", {})
    k = (key, scene.grid.signature)
    if k not in cache:
        g = scene.grid
        x, y, vis = g.forward(s.lat, s.lon, 0.0)
        row, col, inside = g.angles_to_pixel(x, y)
        rowf, colf = g.fractional_index(x, y)
        clat, clon = g.pixel_center(np.where(inside, row, 0), np.where(inside, col, 0))
        valid = vis & inside & np.isfinite(clat)
        from pyproj import Geod
        gd = Geod(a=g.a, b=g.b)
        _, _, dist = gd.inv(s.lon, s.lat, np.where(valid, clon, s.lon), np.where(valid, clat, s.lat))
        vza, vaz = g.viewing_geometry(s.lat, s.lon, np.nan_to_num(s.alt, nan=0.0))
        cache[k] = dict(row=np.where(valid, row, -1), col=np.where(valid, col, -1), valid=valid,
                        rowf=rowf, colf=colf, center_lat=np.where(valid, clat, np.nan),
                        center_lon=np.where(valid, clon, np.nan), geoloc_km=np.where(valid, np.asarray(dist) / 1e3, np.nan),
                        vza=vza, vaz=vaz)
    return cache[k]


def _profile(scene: Scene, s: Samples, plan: dict, cfg: ExtractConfig, sat) -> PX.HeightProfile:
    """Height profile per sample, computed exactly at unique native pixels + sample offsets (smooth field)."""
    g = scene.grid
    valid = plan["valid"]
    key = np.where(valid, plan["row"] * g.shape[1] + plan["col"], -1)
    uk, inv = np.unique(key, return_inverse=True)
    okk = uk >= 0
    ur, uc = uk // g.shape[1], uk % g.shape[1]
    # one representative per unique pixel: mean sample position and altitude within that pixel
    cnt = np.bincount(inv, minlength=uk.size).astype(float)
    mlat = np.bincount(inv, s.lat, uk.size) / cnt
    mlon = np.bincount(inv, s.lon, uk.size) / cnt
    alt = np.nan_to_num(s.alt, nan=0.0)
    malt = np.bincount(inv, alt, uk.size) / cnt
    mlat = np.where(okk, mlat, 0.0)
    mlon = np.where(okk, mlon, 0.0)
    pu = PX.height_profile(g, sat, mlat, mlon, malt, cfg.max_cloud_height_m, cfg.height_step_m)
    # sample = its own ground position + the pixel representative's height-induced displacement
    x0, y0, _ = g.forward(mlat, mlon, malt)
    r0u, c0u = g.fractional_index(x0, y0)
    xs, ys, _ = g.forward(s.lat, s.lon, alt)
    rs, cs = g.fractional_index(xs, ys)
    rowf = rs[:, None] + (pu.rowf - r0u[:, None])[inv]
    colf = cs[:, None] + (pu.colf - c0u[:, None])[inv]
    v = pu.valid[inv] & valid[:, None] & okk[inv][:, None]
    _ = ur, uc
    return PX.HeightProfile(pu.dh, rowf, colf, v, alt)


def _trace_invert(prof: PX.HeightProfile, shape, cth_lookup, reference: str, perturb: float = 0.0):
    """Exact inversion restricted to the apparent-position trace (the only pixels that can be self-consistent)."""
    n, K = prof.rowf.shape
    tr = np.rint(prof.rowf).astype(np.int64)
    tc = np.rint(prof.colf).astype(np.int64)
    ok = prof.valid & (tr >= 0) & (tr < shape[0]) & (tc >= 0) & (tc < shape[1])
    key = np.where(ok, tr * shape[1] + tc, -1)
    uk, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(n, K)
    cth_u = np.full(uk.size, np.nan)
    m = uk >= 0
    if m.any():
        cth_u[m] = cth_lookup(uk[m] // shape[1], uk[m] % shape[1])
    cth = np.where(ok, cth_u[inv], np.nan) + perturb
    dh = cth - (prof.ground_alt[:, None] if reference == "sea_level" else 0.0)
    dhc = np.where(np.isfinite(dh), np.clip(dh, 0.0, prof.dh[-1]), 0.0)
    rf, cf, v = prof.at(dhc)
    cloudy = ok & np.isfinite(dh) & v
    consistent = cloudy & (np.rint(rf) == tr) & (np.rint(cf) == tc)
    mism = np.where(cloudy, np.maximum(np.abs(rf - tr), np.abs(cf - tc)), np.inf)
    idx = np.arange(n)
    ck = np.sort(np.where(consistent, tr * shape[1] + tc, -1), axis=1)
    ncons = ((ck >= 0) & np.concatenate([np.ones((n, 1), bool), np.diff(ck, axis=1) != 0], axis=1)).sum(1) if K else np.zeros(n, int)
    has = ncons > 0
    jbest = np.argmax(np.where(consistent, cth, -np.inf), 1)
    nat_ok = ok[:, 0]
    nat_cloudy = nat_ok & np.isfinite(cth[:, 0])
    jmin = np.argmin(mism, 1)
    mmin = mism[idx, jmin]
    status = np.full(n, PX.STATUS_CODE["invalid"], np.int8)
    sel = np.full(n, -1, np.int64)
    sel[has] = jbest[has]
    status[has] = PX.STATUS_CODE["corrected"]
    clear = ~has & nat_ok & ~nat_cloudy
    sel[clear] = 0
    status[clear] = PX.STATUS_CODE["clear"]
    rest = ~has & nat_ok & nat_cloudy
    near = rest & (mmin <= 1.0)
    sel[near] = jmin[near]
    status[near] = PX.STATUS_CODE["near_consistent"]
    unres = rest & ~near
    sel[unres] = 0
    status[unres] = PX.STATUS_CODE["unresolved"]
    j = np.maximum(sel, 0)
    good = sel >= 0
    mx = np.max(np.where(consistent, cth, -np.inf), 1) if K else np.zeros(n)
    mn = np.min(np.where(consistent, cth, np.inf), 1) if K else np.zeros(n)
    spread = np.where(has, mx - mn, np.nan)
    return dict(row=np.where(good, tr[idx, j], -1), col=np.where(good, tc[idx, j], -1), status=status,
                cth=np.where(good, cth[idx, j] - perturb, np.nan), mismatch=np.where(good & np.isfinite(mism[idx, j]), mism[idx, j], np.nan),
                n_consistent=ncons.astype(np.int16), cth_spread=spread.astype(np.float32))


def _true_location(scene: Scene, sat, rows, cols, height_m):
    """Ground location under a cloud top of ``height_m`` (above ellipsoid) seen in pixel (rows, cols)."""
    g = scene.grid
    lat, lon = g.pixel_center(np.maximum(rows, 0), np.maximum(cols, 0))
    G = g.geodetic_to_ecef(lat, lon, 0.0)
    S = [np.asarray(v, float) for v in sat]
    d = [gg - ss for gg, ss in zip(G, S)]
    h = np.asarray(height_m, float)
    t = np.ones_like(h)
    for _ in range(4):  # Newton on geodetic height along the ray (t < 1: between satellite and surface point)
        P = [ss + t * dd for ss, dd in zip(S, d)]
        _, _, hc = g.ecef_to_geodetic(*P)
        P2 = [ss + (t - 1e-4) * dd for ss, dd in zip(S, d)]
        _, _, hc2 = g.ecef_to_geodetic(*P2)
        dhdt = (hc - hc2) / 1e-4
        t = t - (hc - h) / dhdt
    P = [ss + t * dd for ss, dd in zip(S, d)]
    tl, tn, _ = g.ecef_to_geodetic(*P)
    bad = (rows < 0) | ~np.isfinite(h)
    return np.where(bad, np.nan, tl), np.where(bad, np.nan, tn)


def _gather(vals: dict, uk, rows, cols, width):
    """Values at (rows, cols) from the union read (uk = sorted union keys)."""
    key = rows * width + cols
    if uk.size == 0:  # no valid pixel at all (e.g. every target off-disk)
        out = {}
        for v, (x, valid) in vals.items():
            fill = (-1 if v in CATEGORICAL else 0) if x.dtype.kind in "iu" else np.nan
            out[v] = (np.full(rows.shape, fill, dtype=x.dtype if x.dtype.kind in "iu" else float),
                      np.zeros(rows.shape, bool))
        return out
    j = np.searchsorted(uk, key)
    j = np.clip(j, 0, max(uk.size - 1, 0))
    ok = (rows >= 0) & (uk.size > 0)
    ok &= uk[j] == key if uk.size else ok
    out = {}
    for v, (x, valid) in vals.items():
        if x.dtype.kind in "iu":
            fill = -1 if v in CATEGORICAL else 0
            out[v] = (np.where(ok, x[j], fill), ok & valid[j])
        else:
            out[v] = (np.where(ok, x[j], np.nan), ok & valid[j])
    return out


def process_scene(path: str, name: str | None = None) -> dict:
    """Extract all targets from one scene (runs in a worker; uses the state from :func:`init_worker`)."""
    cfg: ExtractConfig = _STATE["cfg"]
    sets: dict = _STATE["sample_sets"]       # name -> Samples
    cth_src = _STATE.get("cth_source")
    scene = open_scene(path, name)
    ctx_handle = None
    try:
        scene.require(list(cfg.variables))
        g = scene.grid
        W = g.shape[1]
        sat, sat_kind = scene.satellite_ecef()
        res = dict(scene=scene.name, nominal_time=scene.nominal_time, provenance=scene.provenance(),
                   sat_position=sat_kind, flags=scene.variables["cph_ext"].flags if "cph_ext" in scene.variables else {},
                   var_attrs={v: {k: a for k, a in scene.variables[v].attrs.items()
                                  if k in ("units", "long_name", "standard_name", "flag_values", "flag_meanings",
                                           "_FillValue", "scale_factor", "add_offset", "valid_range")}
                              for v in cfg.variables})
        cth_lookup = None
        if cfg.parallax == "cth":
            if cth_src is None:
                raise PX.MissingCTHError("parallax='cth' needs a cloud-top-height source (cth_source); none given")
            cth_lookup, cth_meta, ctx_handle = cth_src.for_scene(scene)
            res["cth_meta"] = cth_meta
        need_r, need_c = [], []
        per = {}
        for sname, s in sets.items():
            plan = _plan(scene, sname, s)
            d = dict(plan=plan)
            used_r, used_c = plan["row"], plan["col"]
            if cfg.parallax in ("cth", "sensitivity"):
                prof = _profile(scene, s, plan, cfg, sat)
                if cfg.parallax == "sensitivity":
                    H = np.asarray(cfg.sensitivity_heights_m, float)
                    sr, sc, sv = PX.sensitivity_pixels(prof, H)
                    inside = sv & (sr >= 0) & (sr < g.shape[0]) & (sc >= 0) & (sc < W)
                    d["sens"] = (np.where(inside, sr, -1), np.where(inside, sc, -1))
                    need_r.append(d["sens"][0].ravel())
                    need_c.append(d["sens"][1].ravel())
                else:
                    inv = _batched(lambda sl: _trace_invert(_slice_prof(prof, sl), g.shape, cth_lookup, cfg.cth_reference), s.n)
                    lo = _batched(lambda sl: _trace_invert(_slice_prof(prof, sl), g.shape, cth_lookup, cfg.cth_reference,
                                                           -cfg.cth_perturbation_m), s.n)
                    hi = _batched(lambda sl: _trace_invert(_slice_prof(prof, sl), g.shape, cth_lookup, cfg.cth_reference,
                                                           cfg.cth_perturbation_m), s.n)
                    inv["stable"] = (lo["row"] == inv["row"]) & (lo["col"] == inv["col"]) & \
                                    (hi["row"] == inv["row"]) & (hi["col"] == inv["col"])
                    inv["alt_rows"] = np.stack([lo["row"], hi["row"]], 1)
                    inv["alt_cols"] = np.stack([lo["col"], hi["col"]], 1)
                    tl, tn = _true_location(scene, sat, inv["row"], inv["col"], np.where(
                        np.isfinite(inv["cth"]), inv["cth"] + (0.0 if cfg.cth_reference == "sea_level" else np.nan_to_num(s.alt, nan=0.0)), 0.0))
                    inv["true_lat"], inv["true_lon"] = tl, tn
                    d["px"] = inv
                    used_r, used_c = inv["row"], inv["col"]
                    need_r += [inv["alt_rows"].ravel(), ]
                    need_c += [inv["alt_cols"].ravel(), ]
            d["used"] = (used_r, used_c)
            need_r += [plan["row"], used_r]
            need_c += [plan["col"], used_c]
            if cfg.neighbourhood and sname in ("points", "midpoints"):
                nr = used_r[:, None] + NBR_OFFSETS[None, :, 0]
                nc = used_c[:, None] + NBR_OFFSETS[None, :, 1]
                okn = (used_r[:, None] >= 0) & (nr >= 0) & (nr < g.shape[0]) & (nc >= 0) & (nc < W)
                d["nbr"] = (np.where(okn, nr, -1), np.where(okn, nc, -1))
                need_r.append(d["nbr"][0].ravel())
                need_c.append(d["nbr"][1].ravel())
            if sname == "midpoints" and cfg.nearest_valid_radius > 0:
                R = cfg.nearest_valid_radius
                off = np.array([(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1)])
                off = off[np.argsort(np.hypot(off[:, 0], off[:, 1]), kind="stable")]
                nr = used_r[:, None] + off[None, :, 0]
                nc = used_c[:, None] + off[None, :, 1]
                okn = (used_r[:, None] >= 0) & (nr >= 0) & (nr < g.shape[0]) & (nc >= 0) & (nc < W)
                d["nv"] = (np.where(okn, nr, -1), np.where(okn, nc, -1), np.hypot(off[:, 0], off[:, 1]))
                need_r.append(d["nv"][0].ravel())
                need_c.append(d["nv"][1].ravel())
            per[sname] = d
        R_ = np.concatenate(need_r) if need_r else np.zeros(0, np.int64)
        C_ = np.concatenate(need_c) if need_c else np.zeros(0, np.int64)
        keys = np.unique(np.where(R_ >= 0, R_ * W + C_, -1))
        keys = keys[keys >= 0]
        vals = scene.read_pixels(list(cfg.variables), keys // W, keys % W, method=cfg.read_method)
        res["n_pixels_read"] = int(keys.size)
        for sname, d in per.items():
            s = sets[sname]
            plan = d["plan"]
            ur, uc = d["used"]
            out = dict(row=ur.astype(np.int32), col=uc.astype(np.int32), native_row=plan["row"].astype(np.int32),
                       native_col=plan["col"].astype(np.int32), geoloc_km=plan["geoloc_km"].astype(np.float32),
                       native_lat=plan["center_lat"], native_lon=plan["center_lon"], vza=plan["vza"].astype(np.float32))
            ula, ulo = g.pixel_center(np.maximum(ur, 0), np.maximum(uc, 0))
            out["used_lat"] = np.where(ur >= 0, ula, np.nan)
            out["used_lon"] = np.where(ur >= 0, ulo, np.nan)
            gv = _gather(vals, keys, ur, uc, W)
            out["values"] = gv
            if cfg.parallax != "none":
                out["native_values"] = _gather(vals, keys, plan["row"], plan["col"], W)
            off = scan_offset_seconds(np.where(ur >= 0, ur, -1), g.shape[0])
            out["scan_offset_s"] = off.astype(np.float32)
            if "px" in d:
                out["px"] = d["px"]
            if "sens" in d:
                sr, sc = d["sens"]
                out["sens"] = dict(row=sr.astype(np.int32), col=sc.astype(np.int32),
                                   values={v: _gather({v: vals[v]}, keys, sr.ravel(), sc.ravel(), W)[v]
                                           for v in CATEGORICAL if v in vals})
            if "nbr" in d:
                nr, nc = d["nbr"]
                out["nbr"] = {v: _gather({v: vals[v]}, keys, nr.ravel(), nc.ravel(), W)[v]
                              for v in CATEGORICAL if v in vals}
                out["nbr_shape"] = nr.shape
            if "nv" in d:
                nr, nc, dist = d["nv"]
                cv, cok = _gather({"cph_ext": vals["cph_ext"]}, keys, nr.ravel(), nc.ravel(), W)["cph_ext"]
                cok = cok.reshape(nr.shape)
                j = np.argmax(cok, 1)
                anyv = cok.any(1)
                ii = np.arange(nr.shape[0])
                out["nearest_valid"] = dict(row=np.where(anyv, nr[ii, j], -1), col=np.where(anyv, nc[ii, j], -1),
                                            dist_px=np.where(anyv, dist[j], np.nan),
                                            values=_gather(vals, keys, np.where(anyv, nr[ii, j], -1),
                                                           np.where(anyv, nc[ii, j], -1), W))
            res[sname] = out
        return res
    finally:
        scene.close()
        if ctx_handle is not None:
            ctx_handle.close()


def _slice_prof(p: PX.HeightProfile, sl):
    return PX.HeightProfile(p.dh, p.rowf[sl], p.colf[sl], p.valid[sl], p.ground_alt[sl])


def _batched(fn, n, batch=20000):
    parts = [fn(slice(i, min(n, i + batch))) for i in range(0, max(n, 1), batch)] if n else [fn(slice(0, 0))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def class_codes() -> tuple:
    return CPH_EXT_VALID


def scene_interval(nominal, offset_s, cfg: ExtractConfig):
    ms = np.where(np.isfinite(offset_s), np.rint(offset_s * 1000), 0).astype("int64").astype("timedelta64[ms]")
    t = np.datetime64(nominal, "ms") + ms
    t = np.where(np.isfinite(offset_s), t, np.datetime64("NaT", "ms"))
    return t, interval_start(t, cfg.interval_minutes, cfg.interval_origin)
