"""Day-by-day LI processing for many sites (resumable), and per-station DSD + LI merge."""
from __future__ import annotations

import datetime as dt
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .access import download_days, parse_local_name
from .features import DEFAULT_RADII_KM, day_features
from .merge import merge_station, to_flat_table


def _write_nc(ds: xr.Dataset, path: Path):
    tmp = path.with_suffix(".tmp.nc")
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    ds.to_netcdf(tmp, engine="h5netcdf", encoding=enc)
    os.replace(tmp, path)


def run_li(tok, sites: pd.DataFrame, days_by_site: dict, raw_dir, parts_dir, product: str = "LFL",
           day_workers: int = 2, dl_workers: int = 6, radii_km=DEFAULT_RADII_KM, conf_max: float = 0.5,
           ref_radius_km: float = 20.0, keep_raw: bool = True, retry_passes: int = 2, log=print) -> pd.DataFrame:
    """Download LI for every day any site needs and write ``parts_dir/li_<YYYYMMDD>.nc`` (site, time). Resumable."""
    raw_dir, parts_dir = Path(raw_dir), Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    need = {}
    for s, days in days_by_site.items():
        for d in days:
            need.setdefault(pd.Timestamp(d).normalize(), set()).add(str(s))
    todo = sorted(need)
    log(f"LI {product}: {len(todo)} days for {len(days_by_site)} sites (~{len(todo) * 0.045:.1f} GB of LFL)")
    rows = []

    def one(day):
        part = parts_dir / f"li_{day:%Y%m%d}.nc"
        want = sorted(need[day])
        if part.exists():
            with xr.open_dataset(part, engine="h5netcdf") as old:
                if set(want) <= set(old.site.values.astype(str)):
                    return dict(day=day, status="exists", n_files=None)
        files = download_days(tok, [day], raw_dir, product, workers=dl_workers, log=lambda *a: None)
        ds = day_features(files, sites[sites.site_id.astype(str).isin(want)], day, radii_km, conf_max, ref_radius_km)
        _write_nc(ds, part)
        if not keep_raw:
            for f in files:
                a, b = parse_local_name(f)
                if a >= day.tz_localize("UTC") and b <= day.tz_localize("UTC") + pd.Timedelta(days=1):
                    Path(f).unlink(missing_ok=True)
        return dict(day=day, status="ok", n_files=len(files), coverage=float(ds.li_coverage.mean()))

    def safe(day):
        try:
            return one(day)
        except Exception as e:  # noqa: BLE001
            return dict(day=day, status=f"failed: {type(e).__name__}: {str(e)[:200]}")

    import time as _time

    pending = list(todo)
    for attempt in range(1 + retry_passes):
        if attempt:
            log(f"LI: {len(pending)} day(s) failed (network/Data Store); retry pass {attempt}/{retry_passes} in "
                f"{120 * attempt} s")
            _time.sleep(120 * attempt)
        results = {}
        with ThreadPoolExecutor(day_workers) as ex:
            for k, r in enumerate(ex.map(safe, pending), 1):
                results[r["day"]] = r
                if k % 10 == 0 or k == len(pending) or not str(r["status"]).startswith(("ok", "exists")):
                    log(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} LI day {k}/{len(pending)} {r['day']:%Y-%m-%d}: "
                        f"{str(r['status'])[:160]}")
        rows = [r for r in rows if r["day"] not in results] + list(results.values())
        pending = [d for d, r in results.items() if str(r["status"]).startswith("failed")]
        if not pending:
            break
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def assemble_site(parts_dir, site: str, days=None) -> xr.Dataset:
    """Concatenate one site's minutes over its days (only the days given, if ``days``)."""
    parts = sorted(Path(parts_dir).glob("li_*.nc"))
    if days is not None:
        keep = {f"li_{pd.Timestamp(d):%Y%m%d}.nc" for d in days}
        parts = [p for p in parts if p.name in keep]
    dss = []
    for p in parts:
        with xr.open_dataset(p, engine="h5netcdf") as ds:
            if site in ds.site.values.astype(str):
                dss.append(ds.sel(site=site).load())
    if not dss:
        return xr.Dataset()
    return xr.concat(dss, dim="time", combine_attrs="override").sortby("time")


def merge_and_write(l2e: xr.Dataset, li: xr.Dataset, out_dir, station_key: str, meta: dict | None = None) -> dict:
    """Write ``<station>__DSD_LI_1MIN.nc`` (full L2E incl. spectra + LI) and a flat ``.parquet`` (or ``.csv.gz``)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = merge_station(l2e, li)
    m.attrs.update({f"station_{k}": str(v) for k, v in (meta or {}).items()})
    _write_nc(m, out_dir / f"{station_key}__DSD_LI_1MIN.nc")
    flat = to_flat_table(m)
    try:
        flat.to_parquet(out_dir / f"{station_key}__DSD_LI_1MIN.parquet", index=False)
        table = f"{station_key}__DSD_LI_1MIN.parquet"
    except ImportError:
        flat.to_csv(out_dir / f"{station_key}__DSD_LI_1MIN.csv.gz", index=False)
        table = f"{station_key}__DSD_LI_1MIN.csv.gz"
    from .dsd import time_series

    cov = m["li_coverage"].values if "li_coverage" in m else np.array([])
    rk = next((v for v in m.data_vars if v.startswith("li_n_flash_r20km") and "pm" not in v), None)
    return dict(station=station_key, n_minutes=int(m.sizes["time"]),
                n_rain_minutes=int((time_series(m, "R") >= 0.1).sum()) if "R" in m else None,
                li_covered_minutes=int((cov > 0).sum()) if cov.size else 0,
                minutes_flash_r20km=int((m[rk] > 0).sum()) if rk else None, table=table)
