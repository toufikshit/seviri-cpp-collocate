"""Read an MTG LI-2-LFL (Lightning Flashes) BODY netCDF into a flat flash table.

Scale factors, offsets and fill values are taken from each variable's attributes. ``confidence`` follows the LI L2
format specification (EUM/MTG/SPE/10/0452, LI-2-LFL ``flash_filter_confidence``): **0 = high confidence of a true
flash, 1 = low confidence**. ``footprint_px`` is the number of LI pixels in the flash footprint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LI_EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
COLUMNS = ["time", "lat", "lon", "radiance", "duration_ms", "footprint_px", "n_groups", "n_events", "confidence"]


def _attr(v, name, default):
    a = v.attrs.get(name, default)
    a = np.asarray(a).ravel()
    return a[0] if a.size else default


def _decode(v, as_float=True):
    raw = v[...]
    fill = v.attrs.get("_FillValue")
    x = raw.astype("float64") if as_float else raw
    if fill is not None:
        x = np.where(raw == np.asarray(fill).ravel()[0], np.nan, x)
    sf, ao = float(_attr(v, "scale_factor", 1.0)), float(_attr(v, "add_offset", 0.0))
    return x * sf + ao


def read_lfl(path) -> tuple[pd.DataFrame, dict]:
    """Return (flashes, meta). ``meta`` holds the file-level L1b warning flags (0 = no warning)."""
    import h5py

    with h5py.File(path, "r") as f:
        n = f["flash_time"].shape[0] if "flash_time" in f else 0
        meta = {k: int(np.asarray(f[k][()]).max()) if k in f and np.asarray(f[k][()]).size else 0
                for k in ("l1b_geolocation_warning", "l1b_missing_warning", "l1b_radiometric_warning")}
        if n == 0:
            return pd.DataFrame(columns=COLUMNS), meta
        secs = f["flash_time"][...].astype("float64")
        df = pd.DataFrame({
            "time": LI_EPOCH + pd.to_timedelta(secs, unit="s"),
            "lat": _decode(f["latitude"]),
            "lon": _decode(f["longitude"]),
            "radiance": _decode(f["radiance"]),
            "duration_ms": f["flash_duration"][...].astype("float64"),
            "footprint_px": f["flash_footprint"][...].astype("float64"),
            "n_groups": f["number_of_groups"][...].astype("float64"),
            "n_events": f["number_of_events"][...].astype("float64"),
            # float32 scale_factor 0.004000000189989805 -> raw 250 decodes to 1.0000000475; round to the 0.004 step
            "confidence": np.round(_decode(f["flash_filter_confidence"]), 3),
        })
    df = df[np.isfinite(df.lat) & np.isfinite(df.lon)]
    return df.reset_index(drop=True), meta
