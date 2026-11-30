"""Merge 1-min DISDRODB L2E with per-minute MTG LI site features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def _naive_utc(t):
    t = pd.DatetimeIndex(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t


def add_window_counts(li: xr.Dataset, half_window_min: int = 1) -> xr.Dataset:
    """Add ``<count>_pm<k>min``: counts in [t - k min, t + k + 1 min), robust to a +-k-minute label offset.

    Computed on a regular minute grid, so windows run across consecutive days. NaN where no minute of the window has
    LI data.
    """
    li = li.sortby("time")
    t = _naive_utc(li.time.values)
    full = pd.date_range(t.min(), t.max(), freq="min")
    g = li.reindex(time=full)
    w = 2 * half_window_min + 1
    covered = (g["li_coverage"] > 0).rolling(time=w, center=True, min_periods=1).max()
    for k in [v for v in li.data_vars if v.startswith(("li_n_flash", "li_radiance_sum", "li_groups_sum"))]:
        s = g[k].rolling(time=w, center=True, min_periods=1).sum()   # NaN minutes count as 0 here ...
        g[f"{k}_pm{half_window_min}min"] = s.where(covered > 0)      # ... and the window is NaN only if fully uncovered
        g[f"{k}_pm{half_window_min}min"].attrs["description"] = (
            f"{k} summed over [t-{half_window_min} min, t+{half_window_min + 1} min) (robust to label offsets)")
    return g.sel(time=_naive_utc(li.time.values))


def merge_station(l2e: xr.Dataset, li: xr.Dataset, half_window_min: int = 1) -> xr.Dataset:
    """Attach LI features (one site, dim ``time``) to every L2E 1-min timestep (exact minute match)."""
    if "site" in li.dims:
        li = li.squeeze("site", drop=True)
    l2e = l2e.assign_coords(time=_naive_utc(l2e.time.values))
    off_minute = int((pd.DatetimeIndex(l2e.time.values).second != 0).sum())
    key = pd.DatetimeIndex(l2e.time.values).floor("min")
    li_w = add_window_counts(li, half_window_min) if li.sizes.get("time", 0) else li
    li_on = li_w.reindex(time=key)
    out = l2e.copy()
    for v in li_on.data_vars:
        out[v] = ("time", li_on[v].values)
        out[v].attrs = li_on[v].attrs
    out.attrs.update({k: v for k, v in li.attrs.items() if k.startswith("li_")})
    out.attrs.update(li_dsd_merge="LI minute = floor(L2E time to the minute); L2E time is the interval start "
                                  "(DISDRODB); *_pm1min variables absorb a +-1 min labelling difference",
                     li_l2e_timesteps_not_on_minute=off_minute)
    return out


def to_flat_table(ds: xr.Dataset) -> pd.DataFrame:
    """Time-indexed table of every scalar-per-minute quantity.

    Variables on (time,) become columns as they are. Variables on time plus small *label* dimensions (DISDRODB L2E:
    ``velocity_method``, ``source``) become one column per label, e.g. ``R_theoretical_velocity``. Spectra (dimensions
    over diameter/velocity bins) are left out: they stay in the netCDF.
    """
    cols = {"time": pd.DatetimeIndex(ds.time.values)}
    for v in ds.data_vars:
        dims = ds[v].dims
        if not dims or dims[0] != "time":
            continue
        other = dims[1:]
        if not other:
            cols[v] = ds[v].values
        elif all("bin" not in d and ds.sizes[d] <= 8 for d in other):
            st = ds[v].stack(_lbl=other)
            for k in range(st.sizes["_lbl"]):
                lab = st["_lbl"].values[k]
                lab = lab if isinstance(lab, tuple) else (lab,)
                cols[v + "_" + "_".join(str(x) for x in lab)] = st.isel(_lbl=k).values
    return pd.DataFrame(cols)
