"""Cloud-top-height (CTH) parallax for SEVIRI, and its inversion for ground targets.

Geometry (exact line of sight on the grid ellipsoid, no flat-Earth or fixed-shift approximation)
-------------------------------------------------------------------------------------------------
A cloud top C at height H above a ground target T is seen by the satellite S along the ray S->C. The level-2 grid
geolocates every pixel on the ellipsoid surface (h = 0), so the pixel that shows C is the pixel containing the
*apparent* position A = first intersection of the ray S->C with the ellipsoid. A lies on the far side of T as
seen from the sub-satellite point, at a distance of roughly H * tan(VZA). ``S`` is the file's actual satellite
position (``subsatellite_lon/lat/alt``); the nominal position is used only to map A to grid angles, because the
level-1.5 image is rectified to the nominal projection.

Inversion (which pixel carries the cloud that is over T?)
---------------------------------------------------------
Given CTH on the native grid (height h_p of the cloud top seen in pixel p, i.e. at p's apparent position), the
cloud over T is the one in a pixel p that is *self-consistent*: the apparent pixel of a cloud top of height h_p
over T is p itself, ``pixel(A(T, h_p)) == p``. For each target we evaluate all candidates in a window that
covers the largest plausible displacement and choose

1. ``corrected``: the highest self-consistent cloud (top of the column over T) - ambiguities are counted;
2. ``clear``: no cloudy candidate is consistent and the native pixel has no CTH -> native pixel;
3. ``near_consistent``: no exact match; the cloudy candidate with the smallest mismatch (<= ``tol_px``);
4. ``unresolved``: nothing within ``tol_px``: native pixel kept but flagged (e.g. T hidden under a displaced cloud).

Categorical classes are never interpolated: the output is always the code of one selected pixel.
Without CTH the ``cth`` mode refuses to run; the ``sensitivity`` mode reports the pixels for prescribed heights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .projection import GeosGrid

STATUS = {0: "native", 1: "corrected", 2: "clear", 3: "near_consistent", 4: "unresolved", 5: "invalid"}
STATUS_CODE = {v: k for k, v in STATUS.items()}


class MissingCTHError(RuntimeError):
    """CTH-based parallax correction was requested but no cloud-top height is available."""


def apparent_position(grid: GeosGrid, sat, lat, lon, height_m):
    """Apparent ellipsoid position of a point at geodetic ``height_m`` above (lat, lon) seen from ``sat`` (ECEF).

    Returns (lat_a, lon_a, x, y, valid); x/y are the nominal-grid scanning angles of the apparent position.
    ``valid`` is False when the Earth hides the point or the ray misses the Earth.
    """
    lat, lon, H = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float), np.asarray(height_m, float))
    C = grid.geodetic_to_ecef(lat, lon, H)
    S = [np.asarray(s, float) for s in sat]
    d = [c - s for c, s in zip(C, S)]
    a2, b2 = grid.a ** 2, grid.b ** 2
    A = (d[0] ** 2 + d[1] ** 2) / a2 + d[2] ** 2 / b2
    B = 2.0 * ((S[0] * d[0] + S[1] * d[1]) / a2 + S[2] * d[2] / b2)
    Cc = (S[0] ** 2 + S[1] ** 2) / a2 + S[2] ** 2 / b2 - 1.0
    disc = B * B - 4.0 * A * Cc
    with np.errstate(invalid="ignore", divide="ignore"):
        t = 2.0 * Cc / (-B + np.sqrt(disc))  # near root, cancellation-free (B < 0)
    P = [s + t * di for s, di in zip(S, d)]
    lat_a, lon_a, _ = grid.ecef_to_geodetic(*P)
    x, y = grid.ecef_to_angles(*P)
    valid = np.isfinite(t) & (disc > 0) & (t >= 1.0 - 1e-9)
    zero = H == 0.0
    # exactly on the ellipsoid: the apparent position is the point itself
    x0, y0, _ = grid.forward(lat, lon, 0.0)
    x = np.where(zero, x0, x)
    y = np.where(zero, y0, y)
    lat_a = np.where(zero, lat, lat_a)
    lon_a = np.where(zero, lon, lon_a)
    valid = np.where(zero, True, valid)
    return lat_a, lon_a, x, y, valid


def displacement_km(grid: GeosGrid, lat, lon, lat_a, lon_a):
    """(east, north, total) displacement in km of the apparent position from the ground point (geodesic)."""
    from pyproj import Geod
    g = Geod(a=grid.a, b=grid.b)
    az, _, dist = g.inv(np.asarray(lon, float), np.asarray(lat, float), np.asarray(lon_a, float), np.asarray(lat_a, float))
    az = np.radians(az)
    dist = np.asarray(dist) / 1e3
    return dist * np.sin(az), dist * np.cos(az), dist


@dataclass
class HeightProfile:
    """Apparent fractional pixel coordinates of targets for cloud tops at ``dh`` metres above each target."""
    dh: np.ndarray          # (k,) heights above the target ground (m)
    rowf: np.ndarray        # (n, k)
    colf: np.ndarray        # (n, k)
    valid: np.ndarray       # (n, k)
    ground_alt: np.ndarray  # (n,)

    def at(self, dh_target):
        """Interpolate (rowf, colf, valid) at per-pair heights ``dh_target`` (n, m) for each target row."""
        dh_target = np.asarray(dh_target, float)
        k = np.clip(np.searchsorted(self.dh, dh_target, side="right") - 1, 0, self.dh.size - 2)
        w = (dh_target - self.dh[k]) / (self.dh[k + 1] - self.dh[k])
        n_idx = np.arange(self.rowf.shape[0])[:, None] if dh_target.ndim == 2 else np.arange(self.rowf.shape[0])
        r = self.rowf[n_idx, k] * (1 - w) + self.rowf[n_idx, k + 1] * w
        c = self.colf[n_idx, k] * (1 - w) + self.colf[n_idx, k + 1] * w
        v = self.valid[n_idx, k] & self.valid[n_idx, k + 1] & (dh_target >= self.dh[0]) & (dh_target <= self.dh[-1])
        return r, c, v


def height_profile(grid: GeosGrid, sat, lat, lon, ground_alt_m=None, max_height_m: float = 20000.0,
                   step_m: float = 250.0) -> HeightProfile:
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    z = np.zeros_like(lat) if ground_alt_m is None else np.nan_to_num(np.asarray(ground_alt_m, float), nan=0.0)
    dh = np.arange(0.0, max_height_m + step_m / 2, step_m)
    H = z[:, None] + dh[None, :]
    _, _, x, y, v = apparent_position(grid, sat, lat[:, None], lon[:, None], H)
    r, c = grid.fractional_index(x, y)
    return HeightProfile(dh, r, c, v & np.isfinite(r) & np.isfinite(c), z)


def search_radius_px(prof: HeightProfile) -> np.ndarray:
    """Per-target window half-width (pixels) covering every apparent position up to the profile's max height."""
    r0 = np.rint(prof.rowf[:, 0])
    c0 = np.rint(prof.colf[:, 0])
    dr = np.nanmax(np.abs(np.where(prof.valid, prof.rowf, np.nan) - r0[:, None]), axis=1)
    dc = np.nanmax(np.abs(np.where(prof.valid, prof.colf, np.nan) - c0[:, None]), axis=1)
    return np.ceil(np.nan_to_num(np.maximum(dr, dc), nan=0.0)).astype(int) + 1


def candidate_pixels(prof: HeightProfile, shape, radius=None):
    """Per-target candidate pixels: square window around the native pixel. Returns (rows, cols, mask) (n, m)."""
    R = search_radius_px(prof) if radius is None else np.full(prof.rowf.shape[0], int(radius))
    Rmax = int(R.max()) if R.size else 0
    off = np.arange(-Rmax, Rmax + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    dr, dc = dr.ravel(), dc.ravel()
    r0 = np.rint(prof.rowf[:, 0]).astype(np.int64)
    c0 = np.rint(prof.colf[:, 0]).astype(np.int64)
    rows = r0[:, None] + dr[None, :]
    cols = c0[:, None] + dc[None, :]
    mask = (np.abs(dr)[None, :] <= R[:, None]) & (np.abs(dc)[None, :] <= R[:, None])
    mask &= (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1]) & prof.valid[:, :1]
    return rows, cols, mask


@dataclass
class ParallaxResult:
    row: np.ndarray            # selected pixel
    col: np.ndarray
    status: np.ndarray         # STATUS codes
    cth_m: np.ndarray          # CTH of the selected pixel (NaN if none)
    mismatch_px: np.ndarray    # Chebyshev distance between selected pixel and apparent position (pixels)
    n_consistent: np.ndarray   # number of self-consistent cloudy candidates
    cth_spread_m: np.ndarray   # max - min CTH among consistent candidates
    native_row: np.ndarray
    native_col: np.ndarray


def invert(prof: HeightProfile, shape, cth_lookup, cth_reference: str = "sea_level", tol_px: float = 1.0,
           radius=None) -> ParallaxResult:
    """Select, for every target, the pixel whose cloud top lies over the target (see module docstring).

    ``cth_lookup(rows, cols) -> heights (m)``, NaN where there is no cloud/no retrieval; called ONCE with the
    union of candidate pixels. ``cth_reference``: 'sea_level' (height above the ellipsoid/MSL; geoid ignored)
    or 'ground' (height above the target's terrain).
    """
    rows, cols, mask = candidate_pixels(prof, shape, radius)
    n, m = rows.shape
    key = rows * shape[1] + cols
    uk, inv = np.unique(np.where(mask, key, -1), return_inverse=True)
    inv = inv.reshape(n, m)
    okk = uk >= 0
    cth_u = np.full(uk.size, np.nan)
    if okk.any():
        cth_u[okk] = np.asarray(cth_lookup(uk[okk] // shape[1], uk[okk] % shape[1]), float)
    cth = np.where(mask, cth_u[inv], np.nan)
    dh = cth - (prof.ground_alt[:, None] if cth_reference == "sea_level" else 0.0)
    dh = np.where(np.isfinite(dh), np.clip(dh, 0.0, prof.dh[-1]), np.nan)
    rf, cf, v = prof.at(np.where(np.isfinite(dh), dh, 0.0))
    cloudy = np.isfinite(dh) & v & mask
    mism = np.maximum(np.abs(rf - rows), np.abs(cf - cols))
    mism = np.where(cloudy, mism, np.inf)
    consistent = cloudy & (np.rint(rf) == rows) & (np.rint(cf) == cols)
    r0 = np.rint(prof.rowf[:, 0]).astype(np.int64)
    c0 = np.rint(prof.colf[:, 0]).astype(np.int64)

    status = np.full(n, STATUS_CODE["invalid"], dtype=np.int8)
    sel = np.full(n, -1, dtype=np.int64)
    ncons = consistent.sum(axis=1)
    has = ncons > 0
    hc = np.where(consistent, cth, -np.inf)
    jbest = np.argmax(hc, axis=1)
    sel[has] = jbest[has]
    status[has] = STATUS_CODE["corrected"]
    spread = np.where(has, np.nanmax(np.where(consistent, cth, np.nan), axis=1) -
                      np.nanmin(np.where(consistent, cth, np.nan), axis=1), np.nan) if n else np.zeros(0)
    # native pixel index within candidates
    jnat = np.argmax((rows == r0[:, None]) & (cols == c0[:, None]) & mask, axis=1)
    nat_ok = mask[np.arange(n), jnat] & (rows[np.arange(n), jnat] == r0) & (cols[np.arange(n), jnat] == c0)
    nat_cloudy = nat_ok & np.isfinite(cth[np.arange(n), jnat])
    clear = ~has & nat_ok & ~nat_cloudy
    sel[clear] = jnat[clear]
    status[clear] = STATUS_CODE["clear"]
    rest = ~has & nat_ok & nat_cloudy
    jmin = np.argmin(mism, axis=1)
    mmin = mism[np.arange(n), jmin]
    near = rest & (mmin <= tol_px + 0.5)
    sel[near] = jmin[near]
    status[near] = STATUS_CODE["near_consistent"]
    unres = rest & ~near
    sel[unres] = jnat[unres]
    status[unres] = STATUS_CODE["unresolved"]
    idx = np.arange(n)
    good = sel >= 0
    srow = np.where(good, rows[idx, np.maximum(sel, 0)], -1)
    scol = np.where(good, cols[idx, np.maximum(sel, 0)], -1)
    scth = np.where(good, cth[idx, np.maximum(sel, 0)], np.nan)
    smis = np.where(good & np.isfinite(mism[idx, np.maximum(sel, 0)]), mism[idx, np.maximum(sel, 0)], np.nan)
    return ParallaxResult(srow, scol, status, scth, smis, ncons, spread,
                          np.where(nat_ok, r0, -1), np.where(nat_ok, c0, -1))


def sensitivity_pixels(prof: HeightProfile, heights_m):
    """Pixels (row, col, valid) that would carry a cloud top at each prescribed height above the target ground."""
    rf, cf, v = prof.at(np.broadcast_to(np.asarray(heights_m, float)[None, :], (prof.rowf.shape[0], len(heights_m))))
    return np.rint(rf).astype(np.int64), np.rint(cf).astype(np.int64), v
