"""Target definitions: point sites and CML paths (CSV readers, checks, geodesic path sampling)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyproj import Geod

WGS84 = Geod(ellps="WGS84")
POINT_REQUIRED = ("site_id", "latitude", "longitude")
CML_REQUIRED = ("link_id", "latitude_a", "longitude_a", "latitude_b", "longitude_b")
CML_OPTIONAL = ("sublink_id", "frequency_ghz", "polarization", "length_km", "cadence_s", "altitude_a_m", "altitude_b_m")


class TargetError(ValueError):
    pass


def _check_latlon(lat, lon, what):
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    bad = ~np.isfinite(lat) | ~np.isfinite(lon) | (np.abs(lat) > 90) | (np.abs(lon) > 180)
    if bad.any():
        raise TargetError(f"{what}: {int(bad.sum())} invalid coordinate(s) (rows {np.where(bad)[0][:10].tolist()})")


def points_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a point table (``site_id, latitude, longitude[, altitude_m]``; extra columns kept)."""
    df = df.copy()
    miss = [c for c in POINT_REQUIRED if c not in df.columns]
    if miss:
        raise TargetError(f"point table lacks columns {miss}; required {POINT_REQUIRED}")
    df["site_id"] = df["site_id"].astype(str)
    if df.site_id.duplicated().any():
        raise TargetError(f"duplicate site_id: {df.site_id[df.site_id.duplicated()].tolist()[:10]}")
    _check_latlon(df.latitude, df.longitude, "points")
    if "altitude_m" not in df.columns:
        df["altitude_m"] = np.nan
    df["altitude_m"] = pd.to_numeric(df["altitude_m"], errors="coerce")
    flag = np.zeros(len(df), dtype=np.int8)
    for col in ("position_uncertain", "position_flag"):
        if col in df.columns:
            flag |= df[col].fillna(0).astype(bool).to_numpy().astype(np.int8)
    if "position_uncertainty_m" in df.columns:
        flag |= (pd.to_numeric(df["position_uncertainty_m"], errors="coerce").fillna(0) > 1000).to_numpy().astype(np.int8)
    df["position_uncertain"] = flag.astype(bool)
    df["altitude_missing"] = df["altitude_m"].isna()
    return df.reset_index(drop=True)


def read_points_csv(path) -> pd.DataFrame:
    return points_frame(pd.read_csv(path, dtype={"site_id": str}))


def cmls_frame(df: pd.DataFrame, max_length_km: float = 100.0) -> pd.DataFrame:
    """Validate a CML table and add geodesic length/azimuth and endpoint diagnostics."""
    df = df.copy()
    miss = [c for c in CML_REQUIRED if c not in df.columns]
    if miss:
        raise TargetError(f"CML table lacks columns {miss}; required {CML_REQUIRED}")
    df["link_id"] = df["link_id"].astype(str)
    if "sublink_id" in df.columns:
        df["sublink_id"] = df["sublink_id"].astype(str)
        key = df.link_id + "|" + df.sublink_id
    else:
        key = df.link_id
    if key.duplicated().any():
        raise TargetError(f"duplicate link/sublink ids: {key[key.duplicated()].tolist()[:10]}")
    df["cml_key"] = key
    _check_latlon(df.latitude_a, df.longitude_a, "CML endpoint A")
    _check_latlon(df.latitude_b, df.longitude_b, "CML endpoint B")
    az, _, L = WGS84.inv(df.longitude_a.to_numpy(float), df.latitude_a.to_numpy(float),
                         df.longitude_b.to_numpy(float), df.latitude_b.to_numpy(float))
    df["length_geodesic_km"] = np.asarray(L) / 1e3
    df["azimuth_deg"] = np.asarray(az)
    issues = []
    for i, r in df.iterrows():
        msg = []
        if r.length_geodesic_km < 0.01:
            msg.append("endpoints_identical_or_<10m")
        if r.length_geodesic_km > max_length_km:
            msg.append(f"length_>{max_length_km:g}km")
        if "length_km" in df.columns and pd.notna(r.get("length_km")):
            d = abs(r.length_km - r.length_geodesic_km)
            if d > max(0.2, 0.05 * r.length_geodesic_km):
                msg.append(f"stated_length_{r.length_km:.3f}_vs_geodesic_{r.length_geodesic_km:.3f}km")
        issues.append(";".join(msg))
    df["endpoint_issues"] = issues
    for c in ("altitude_a_m", "altitude_b_m"):
        if c not in df.columns:
            df[c] = np.nan
    return df.reset_index(drop=True)


def read_cmls_csv(path) -> pd.DataFrame:
    return cmls_frame(pd.read_csv(path, dtype={"link_id": str, "sublink_id": str}))


@dataclass
class Samples:
    """Flat arrays of sample points with their owner target and length weight."""
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    owner: np.ndarray    # index of the target (site or CML) each sample belongs to
    weight: np.ndarray   # path-length fraction (sums to 1 per CML; 1 for a point)
    frac: np.ndarray     # position along the path (0..1), 0.5 for points

    @property
    def n(self) -> int:
        return self.lat.size


def point_samples(points: pd.DataFrame) -> Samples:
    n = len(points)
    return Samples(points.latitude.to_numpy(float), points.longitude.to_numpy(float),
                   points.altitude_m.to_numpy(float), np.arange(n), np.ones(n), np.full(n, 0.5))


def path_samples(cmls: pd.DataFrame, step_km, n_min: int = 20, n_max: int = 5000) -> tuple[Samples, np.ndarray]:
    """Equal-length geodesic segments along every path; one sample at each segment midpoint.

    ``step_km`` (scalar or per-link) sets the density; N = clip(ceil(L/step), n_min, n_max). Each sample's weight is
    1/N, i.e. the share of path length it represents. Altitude is interpolated linearly between the endpoints when
    both are given. Returns (samples, n_per_link).
    """
    L = cmls.length_geodesic_km.to_numpy(float)
    step = np.broadcast_to(np.asarray(step_km, float), L.shape)
    N = np.clip(np.ceil(L / step).astype(int), n_min, n_max)
    owner = np.repeat(np.arange(len(cmls)), N)
    start = np.repeat(np.cumsum(N) - N, N)
    k = np.arange(owner.size) - start
    frac = (k + 0.5) / N[owner]
    lo_a = cmls.longitude_a.to_numpy(float)[owner]
    la_a = cmls.latitude_a.to_numpy(float)[owner]
    az = cmls.azimuth_deg.to_numpy(float)[owner]
    lon, lat, _ = WGS84.fwd(lo_a, la_a, az, frac * L[owner] * 1e3)
    alt_a = cmls.altitude_a_m.to_numpy(float)[owner]
    alt_b = cmls.altitude_b_m.to_numpy(float)[owner]
    alt = alt_a + (alt_b - alt_a) * frac
    return Samples(np.asarray(lat), np.asarray(lon), alt, owner, 1.0 / N[owner], frac), N


def midpoints(cmls: pd.DataFrame) -> Samples:
    L = cmls.length_geodesic_km.to_numpy(float)
    lon, lat, _ = WGS84.fwd(cmls.longitude_a.to_numpy(float), cmls.latitude_a.to_numpy(float),
                            cmls.azimuth_deg.to_numpy(float), 0.5 * L * 1e3)
    alt = 0.5 * (cmls.altitude_a_m.to_numpy(float) + cmls.altitude_b_m.to_numpy(float))
    n = len(cmls)
    return Samples(np.asarray(lat), np.asarray(lon), alt, np.arange(n), np.ones(n), np.full(n, 0.5))
