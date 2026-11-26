"""Long tables (one row per target and scene) for downstream pipelines, e.g. the DISDRODB-CPP k-R pipeline.

Integer codes stay integers (-1 = no valid pixel); times are the nominal scene time, the effective observation time and
the start of the user interval containing it. No thresholds or model logic are applied here.
"""
from __future__ import annotations

import pandas as pd
import xarray as xr


def to_table(path_or_ds) -> pd.DataFrame:
    """``points.nc`` -> rows (site_id, time, ...); ``cmls.nc`` -> rows (cml_key, time, ...) with class fractions as
    ``cph_ext_fraction_<code>`` columns."""
    ds = (xr.load_dataset(path_or_ds, mask_and_scale=False, engine="h5netcdf")
          if not isinstance(path_or_ds, xr.Dataset) else path_or_ds)
    key = "site" if "site" in ds.dims else "cml"
    two_d = [v for v in ds.data_vars if ds[v].dims == (key, "time")]
    df = ds[two_d].to_dataframe().reset_index()
    ids = "site_id" if key == "site" else "cml_key"
    if ids not in df.columns:
        df.insert(0, ids, ds[ids].values[df[key].to_numpy()])
    df = df[[ids] + [c for c in df.columns if c != ids]]
    for v in [v for v in ds.data_vars if ds[v].dims == ("time",)]:
        df[v] = ds[v].values[pd.Index(ds.time.values).get_indexer(df.time)]
    if key == "cml":
        for v in ("cph_ext", "cph"):
            if f"{v}_fraction" in ds:
                fr = ds[f"{v}_fraction"].transpose("cml", "time", f"{v}_class").values
                for j, c in enumerate(ds[f"{v}_class"].values):
                    df[f"{v}_fraction_{int(c)}"] = fr[df.cml.to_numpy(), df.time.map(
                        {t: i for i, t in enumerate(ds.time.values)}).to_numpy(), j]
    return df.drop(columns=[key])
