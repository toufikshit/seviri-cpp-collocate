"""Per-site, per-minute MTG LI flash features for one UTC day.

Time convention: minute ``t`` holds flashes with ``t <= flash_time < t + 60 s`` (interval-start labels, as DISDRODB
L1/L2E use). Minutes not covered by any LFL file get NaN, not 0; ``li_coverage`` gives the covered fraction (0-1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .access import parse_local_name
from .lfl import read_lfl

DEFAULT_RADII_KM = (5.0, 10.0, 20.0, 30.0, 50.0)
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _rkey(r):
    return f"{r:g}".replace(".", "p")


def coverage_per_minute(intervals, day0: pd.Timestamp) -> np.ndarray:
    """Fraction (0-1) of each minute of the day covered by the [start, end) file intervals."""
    m0 = (np.arange(1440) * 60.0)
    cov = np.zeros(1440)
    for a, b in intervals:
        a_s, b_s = (a - day0).total_seconds(), (b - day0).total_seconds()
        cov += np.clip(np.minimum(b_s, m0 + 60) - np.maximum(a_s, m0), 0, 60)
    return np.clip(cov / 60.0, 0, 1)


def day_features(files, sites: pd.DataFrame, day, radii_km=DEFAULT_RADII_KM, conf_max: float = 0.5,
                 ref_radius_km: float = 20.0) -> xr.Dataset:
    """xr.Dataset (site, time) with 1440 minutes of ``day`` for every site in ``sites`` (site_id, latitude, longitude).

    ``conf_max``: flashes with ``confidence <= conf_max`` count as confident (0 = high confidence of a true flash).
    """
    radii = sorted(float(r) for r in radii_km)
    rmax, ref = max(radii), float(ref_radius_km)
    day0 = pd.Timestamp(day).tz_localize("UTC") if pd.Timestamp(day).tzinfo is None else pd.Timestamp(day).tz_convert("UTC")
    day0 = day0.normalize()
    day1 = day0 + pd.Timedelta(days=1)
    intervals, warn = [], np.zeros(1440, dtype="int8")
    frames = []
    for f in files:
        a, b = parse_local_name(f)
        if b <= day0 or a >= day1:
            continue
        df, meta = read_lfl(f)
        intervals.append((a, b))
        if any(meta.values()):
            cov_f = coverage_per_minute([(a, b)], day0) > 0
            warn[cov_f] = 1
        frames.append(df[(df.time >= day0) & (df.time < day1)])
    cov = coverage_per_minute(intervals, day0)
    fl = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["time", "lat", "lon"])
    minute = ((fl.time - day0).dt.total_seconds() // 60).astype("int64").to_numpy() if len(fl) else np.zeros(0, "int64")
    lat, lon = fl.lat.to_numpy(dtype=float), fl.lon.to_numpy(dtype=float)
    conf = fl.confidence.to_numpy(dtype=float) if len(fl) else np.zeros(0)
    # no confidence value (fill; LFL files before ~2025 carry none) -> cannot be filtered -> kept, and counted separately
    conf_missing = ~np.isfinite(conf)
    conf_ok = conf_missing | (conf <= conf_max)
    n_s = len(sites)
    out = {f"li_n_flash_r{_rkey(r)}km": np.zeros((n_s, 1440), "float32") for r in radii}
    out.update({f"li_n_flash_all_r{_rkey(r)}km": np.zeros((n_s, 1440), "float32") for r in radii})
    out[f"li_n_flash_noconf_r{_rkey(rmax)}km"] = np.zeros((n_s, 1440), "float32")
    out["li_nearest_flash_km"] = np.full((n_s, 1440), np.inf, "float32")
    for k in ("radiance_sum", "footprint_px_sum", "groups_sum", "duration_ms_max"):
        out[f"li_{k}_r{_rkey(ref)}km"] = np.zeros((n_s, 1440), "float32")
    dlat = rmax / 111.0 + 0.05
    for i, s in enumerate(sites.itertuples()):
        if not len(fl):
            break
        m = np.abs(lat - s.latitude) <= dlat
        dlon = dlat / max(np.cos(np.radians(s.latitude)), 0.05)
        m &= np.abs(((lon - s.longitude + 180) % 360) - 180) <= dlon
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        d = haversine_km(s.latitude, s.longitude, lat[idx], lon[idx])
        keep = d <= rmax
        idx, d = idx[keep], d[keep]
        mi, ok = minute[idx], conf_ok[idx]
        out[f"li_n_flash_noconf_r{_rkey(rmax)}km"][i] = np.bincount(mi[conf_missing[idx]], minlength=1440)[:1440]
        for r in radii:
            out[f"li_n_flash_all_r{_rkey(r)}km"][i] = np.bincount(mi[d <= r], minlength=1440)[:1440]
            sel = ok & (d <= r)
            out[f"li_n_flash_r{_rkey(r)}km"][i] = np.bincount(mi[sel], minlength=1440)[:1440]
        if ok.any():
            np.minimum.at(out["li_nearest_flash_km"][i], mi[ok], d[ok].astype("float32"))
        sel = ok & (d <= ref)
        if sel.any():
            j = idx[sel]
            for k, col in (("radiance_sum", "radiance"), ("footprint_px_sum", "footprint_px"), ("groups_sum", "n_groups")):
                out[f"li_{k}_r{_rkey(ref)}km"][i] = np.bincount(mi[sel], weights=np.nan_to_num(fl[col].to_numpy(float)[j]),
                                                                 minlength=1440)[:1440]
            np.maximum.at(out[f"li_duration_ms_max_r{_rkey(ref)}km"][i], mi[sel], fl.duration_ms.to_numpy(float)[j])
    out["li_nearest_flash_km"][~np.isfinite(out["li_nearest_flash_km"])] = np.nan
    nodata = cov <= 0
    for k in out:
        out[k][:, nodata] = np.nan
    times = pd.date_range(day0.tz_localize(None), periods=1440, freq="min")
    ds = xr.Dataset({k: (("site", "time"), v) for k, v in out.items()},
                    coords={"site": sites.site_id.astype(str).to_numpy(), "time": times})
    ds["li_coverage"] = (("time",), cov.astype("float32"))
    ds["li_l1b_warning"] = (("time",), warn)
    attrs = {   # most specific prefix first
        "li_n_flash_all": "number of all LI flashes (any or no confidence value) within the radius, per minute; "
                          "homogeneous over the whole LI record",
        "li_n_flash_noconf": "flashes within the radius that carry no flash_filter_confidence (fill value): these "
                             "cannot be quality-filtered and are included in li_n_flash_r*",
        "li_n_flash": "number of LI flashes within the radius, per minute, excluding flashes flagged as low confidence "
                      "(flash_filter_confidence > conf_max); flashes without a confidence value are kept",
        "li_nearest_flash_km": f"great-circle distance to the nearest confident flash within {rmax:g} km in the minute",
        "li_coverage": "fraction of the minute covered by downloaded LI-2-LFL files (0 = no LI data -> features NaN)",
        "li_l1b_warning": "1 if any LFL file covering the minute raised an L1b geolocation/missing/radiometric warning",
    }
    for k in ds.data_vars:
        for pfx, txt in attrs.items():
            if k.startswith(pfx):
                ds[k].attrs["description"] = txt
                break
    ds.attrs.update(li_product="MTG LI-2-LFL (EO:EUM:DAT:0691)", li_conf_max=conf_max,
                    li_radii_km=",".join(f"{r:g}" for r in radii), li_ref_radius_km=ref,
                    li_time_label="interval start: minute t holds t <= flash_time < t+60 s (UTC)",
                    li_confidence_note="LFL files from the start of the record (2024) carry no flash_filter_confidence (all fill); "
                                       "those flashes are kept in li_n_flash_r* and counted in li_n_flash_noconf_r*",
                    li_confidence_definition="flash_filter_confidence: 0 = high confidence of a true flash, 1 = low "
                                             "(EUM/MTG/SPE/10/0452)")
    return ds
