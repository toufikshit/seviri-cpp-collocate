"""Run an extraction over many scenes: worker pool, incremental per-scene parts, resume, final NetCDF assembly."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .._version import __version__
from ..cmsaf.integrity import _H5_LOCK
from ..satellite.product_reader import Scene
from . import engine
from .assemble import cmls_dataset, points_dataset
from .targets import cmls_frame, midpoints, path_samples, point_samples, points_frame

# h5netcdf writes/reads standard NetCDF4 files; it avoids a very slow per-variable filter query seen with some
# netCDF4-python builds on Windows (about 0.1 s per variable)
NC_ENGINE = "h5netcdf"
RUN_MANIFEST_COLS = ["scene", "nominal_time", "status", "digest", "n_pixels_read", "seconds", "product_version", "id",
                     "platform_id", "CMSAF_L2_processor", "cth_file", "cth_variable", "cth_units", "cth_reference",
                     "traceback"]

ATTRIBUTION = ("Contains modified CM SAF data: CLAAS-3 CPP (DOI:10.5676/EUM_SAF_CM/CLAAS/V003). "
               "Copyright (c) EUMETSAT. The CM SAF data are owned by EUMETSAT.")


def auto_workers(n_tasks: int, mem_per_worker_mb: float = 300.0, requested=None) -> dict:
    """Workers from the CPUs and memory this job may use (``requested`` int overrides, capped by n_tasks).

    On HPC nodes (PBS/MetaCentrum, SLURM, containers) the job's allocation is used, not the whole node
    (see :mod:`seviri_cpp_collocate.resources`).
    """
    from ..resources import detect
    r = detect()
    cpus, avail = r["cpus"], r["available_mb"]
    by_mem = max(1, int(0.7 * avail // mem_per_worker_mb))
    if requested not in (None, "auto", 0):
        n = int(requested)
    else:
        n = min(cpus, by_mem)
    n = max(1, min(n, max(1, n_tasks)))
    return dict(workers=n, cpus=cpus, available_mb=round(avail), mem_per_worker_mb=round(mem_per_worker_mb),
                by_memory=by_mem, cpu_source=r["sources"]["cpus"], memory_source=r["sources"]["memory"])


def _digest_df(df: pd.DataFrame | None) -> str:
    if df is None:
        return "none"
    return hashlib.sha1(pd.util.hash_pandas_object(df.reset_index(drop=True), index=True).values.tobytes()).hexdigest()[:12]


def _worker_task(path: str, out_dir: str, digest: str):
    t0 = time.time()
    st = engine._STATE
    name = Path(path).name
    res = engine.process_scene(path, name)
    stem = name[:-3] if name.endswith(".nc") else name
    parts = Path(out_dir) / "parts"
    rec = dict(scene=name, nominal_time=str(res["nominal_time"]), status="ok", digest=digest,
               n_pixels_read=res["n_pixels_read"])
    payload = {}
    if "points" in res:
        ds = points_dataset(res, st["points_df"], st["cfg"])
        p = parts / "points" / f"{stem}.nc"
        _write(ds, p)
        payload["points"] = ds
    if "paths" in res:
        ds, prof = cmls_dataset(res, st["cmls_df"], st["sample_sets"]["paths"], st["n_per_link"], st["cfg"])
        _write(ds, parts / "cmls" / f"{stem}.nc")
        payload["cmls"] = ds
        if prof is not None:
            (parts / "profiles").mkdir(parents=True, exist_ok=True)
            write_table(prof, parts / "profiles" / stem)  # .parquet, or .csv.gz without a parquet engine
    rec["seconds"] = round(time.time() - t0, 3)
    for k in ("product_version", "id", "platform_id", "CMSAF_L2_processor"):
        rec[k] = res["provenance"].get(k)
    if "cth_meta" in res:
        rec.update(res["cth_meta"])
    rec["_payload"] = payload  # kept in memory by the parent for assembly (parts on disk serve resume)
    return rec


def _int_fill(name: str):
    if name.startswith("cph") or name.endswith(("_row", "_col")) or name in ("pixel_row", "pixel_col"):
        return -1
    if name.startswith("processing_flag"):
        return 0
    return None


def _write(ds: xr.Dataset, path: Path):
    """Write with compression; integer class codes keep their CM SAF fill (-1) as a CF _FillValue."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    enc = {}
    for v in list(ds.data_vars) + list(ds.coords):
        da = ds[v]
        da.attrs.pop("_FillValue", None)
        da.encoding.pop("_FillValue", None)
        if da.dtype.kind in "fiu" and v not in ds.dims:
            e = {"zlib": True, "complevel": 4}
            if da.dtype.kind == "f":
                e["_FillValue"] = np.nan
            else:
                e["_FillValue"] = _int_fill(v)
            enc[v] = e
        elif da.dtype.kind == "M":
            enc[v] = {"units": "milliseconds since 1970-01-01 00:00:00", "dtype": "int64", "_FillValue": np.iinfo(np.int64).min}
    ds.to_netcdf(tmp, encoding=enc, engine=NC_ENGINE)
    os.replace(tmp, path)


def load_part(path) -> xr.Dataset:
    """Load an output file keeping integer codes as integers (no float/NaN conversion of class codes)."""
    ds = xr.load_dataset(path, mask_and_scale=False, engine=NC_ENGINE)
    for v in ds.variables:
        if ds[v].dtype.kind == "f" and "_FillValue" in ds[v].attrs:
            ds[v].attrs.pop("_FillValue")
    return ds


def _local(i, total, rec, log):
    if log:
        log(f"[{i}/{total}] {rec.get('scene')} {rec.get('status')} {rec.get('seconds', '')}s")


def run(scenes, out_dir, points: pd.DataFrame | None = None, cmls: pd.DataFrame | None = None,
        cfg: engine.ExtractConfig | None = None, cth_source=None, workers="auto", resume: bool = True,
        log=print) -> dict:
    """Extract all targets from all scenes. Returns a summary dict (paths of the assembled outputs, timings)."""
    cfg = cfg or engine.ExtractConfig()
    if points is not None and "position_uncertain" not in points.columns:
        points = points_frame(points)
    if cmls is not None and "cml_key" not in cmls.columns:
        cmls = cmls_frame(cmls)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenes = sorted({str(Path(s)) for s in scenes}, key=lambda p: Path(p).name)
    if not scenes:
        raise ValueError("no scenes given")
    if points is None and cmls is None:
        raise ValueError("give points and/or cmls")
    if cfg.parallax == "cth" and cth_source is None:
        from ..satellite.parallax import MissingCTHError
        raise MissingCTHError("parallax='cth' needs a cloud-top-height source; CPP files contain no CTH. Use "
                              "parallax='sensitivity' (no CTH needed) or provide CM SAF CTX files via cth_dir.")
    # sampling density from the first scene's grid (pixel spacing at each link midpoint)
    state = dict(cfg=cfg, sample_sets={}, cth_source=cth_source)
    t_setup = time.time()
    with _H5_LOCK, Scene(scenes[0]) as s0:
        g = s0.grid
        if points is not None:
            state["sample_sets"]["points"] = point_samples(points)
            state["points_df"] = points
        if cmls is not None:
            mid = midpoints(cmls)
            r, c, ok = g.latlon_to_pixel(mid.lat, mid.lon)
            dxk, dyk = g.pixel_size_km(np.where(ok, r, 1856), np.where(ok, c, 1856))
            step = np.minimum(dxk, dyk) / cfg.samples_per_pixel
            samp, n_per = path_samples(cmls, step)
            state["sample_sets"]["paths"] = samp
            state["sample_sets"]["midpoints"] = mid
            state["cmls_df"] = cmls
            state["n_per_link"] = n_per
    digest = hashlib.sha1((cfg.digest() + _digest_df(points) + _digest_df(cmls) + __version__).encode()).hexdigest()[:12]
    man_p = out / "parts" / "manifest.csv"
    done = set()
    if resume and man_p.exists():
        m = pd.read_csv(man_p, dtype=str)
        done = set(m.loc[(m.status == "ok") & (m.digest == digest), "scene"])
    todo = [p for p in scenes if Path(p).name not in done]
    n_samp = sum(s.n for s in state["sample_sets"].values())
    K = int(cfg.max_cloud_height_m / cfg.height_step_m) + 1 if cfg.parallax != "none" else 1
    # measured: ~180-250 MB per worker for 36k-104k samples without parallax (validation/BENCHMARK.csv); the
    # parallax trace adds ~10 float64 arrays of samples x K per batch of 20k samples
    mem = 300 + n_samp * 1500 / 2 ** 20 + (min(n_samp, 20000) * K * 8 * 10 / 2 ** 20 if cfg.parallax != "none" else 0)
    wk = auto_workers(len(todo), mem, workers)
    log(f"scenes: {len(scenes)} total, {len(todo)} to process ({len(done)} resumed); samples: {n_samp}; "
        f"workers: {wk['workers']} (cpus {wk['cpus']}, available {wk['available_mb']} MB)")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    recs = []
    mem = {}
    t0 = time.time()

    def flush(rows):
        if rows:
            pd.DataFrame(rows).reindex(columns=RUN_MANIFEST_COLS).to_csv(man_p, mode="a", header=not man_p.exists(),
                                                                         index=False)

    if wk["workers"] == 1:
        engine.init_worker(state)
        for i, p in enumerate(todo, 1):
            try:
                with _H5_LOCK:
                    rec = _worker_task(p, str(out), digest)
                mem[rec["scene"]] = rec.pop("_payload")
            except Exception as e:  # noqa: BLE001
                rec = dict(scene=Path(p).name, status=f"FAILED: {type(e).__name__}: {e}", digest=digest,
                           traceback=traceback.format_exc()[-2000:])
            recs.append(rec)
            flush([rec])
            _local(i, len(todo), rec, log)
    else:
        # never 'fork': callers may run threads that hold locks (e.g. h5py, HTTP pools) at fork time
        import multiprocessing as mp
        ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
        with ProcessPoolExecutor(wk["workers"], mp_context=ctx, initializer=engine.init_worker,
                                 initargs=(state,)) as ex:
            futs = {ex.submit(_worker_task, p, str(out), digest): p for p in todo}
            for i, f in enumerate(as_completed(futs), 1):
                p = futs[f]
                try:
                    rec = f.result()
                    mem[rec["scene"]] = rec.pop("_payload")
                except Exception as e:  # noqa: BLE001
                    rec = dict(scene=Path(p).name, status=f"FAILED: {type(e).__name__}: {e}", digest=digest,
                               traceback=traceback.format_exc()[-2000:])
                recs.append(rec)
                flush([rec])
                if i % 25 == 0 or i == len(todo) or not str(rec.get("status")).startswith("ok"):
                    _local(i, len(todo), rec, log)
    elapsed = time.time() - t0
    summary = dict(n_scenes=len(scenes), n_processed=len(todo), n_resumed=len(done), seconds=round(elapsed, 2),
                   setup_seconds=round(t0 - t_setup, 2), workers=wk, n_samples=int(n_samp), digest=digest,
                   failed=[r["scene"] for r in recs if not str(r.get("status")).startswith("ok")])
    summary["scenes_per_second"] = round(len(todo) / elapsed, 3) if elapsed > 0 and todo else None
    t_as = time.time()
    with _H5_LOCK:  # HDF5 in this thread; callers may verify downloads in other threads meanwhile
        summary.update(assemble_outputs(out, scenes, cfg, digest, points, cmls, cth_source, mem))
    summary["assembly_seconds"] = round(time.time() - t_as, 2)
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def assemble_outputs(out: Path, scenes, cfg, digest, points, cmls, cth_source, mem=None) -> dict:
    """Concatenate the per-scene parts (only those of this configuration) into points.nc / cmls.nc."""
    man = pd.read_csv(out / "parts" / "manifest.csv", dtype=str).reindex(columns=RUN_MANIFEST_COLS)
    man = man[(man.status == "ok") & (man.digest == digest)].drop_duplicates("scene", keep="last")
    if man.empty:
        return {}
    names = {Path(s).name for s in scenes}
    man = man[man.scene.isin(names)].sort_values("nominal_time")
    res = {}
    prov = dict(software="seviri-cpp-collocate", software_version=__version__, created_utc=dt.datetime.now(
        dt.timezone.utc).isoformat(timespec="seconds"), config=json.dumps(engine.asdict(cfg), default=str),
        config_digest=digest, n_source_scenes=int(len(man)), source_attribution=ATTRIBUTION,
        parallax_mode=cfg.parallax, cth_source=getattr(cth_source, "description", "none"),
        Conventions="CF-1.8", scan_time_source="CM SAF CLAAS-3 aux acq_time per image row",
        geolocation="native MSG geostationary grid from each file's projection attributes and x/y axes")
    for kind, df in (("points", points), ("cmls", cmls)):
        if df is None:
            continue
        mem = mem or {}
        dss = []
        for sc in man.scene:
            if kind in mem.get(sc, {}):
                dss.append(mem[sc][kind])
            else:
                f = out / "parts" / kind / (sc[:-3] + ".nc")
                if f.exists():
                    dss.append(load_part(f))
        if not dss:
            continue
        ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal", compat="override", join="override")
        ds = ds.sortby("time")
        ds.attrs.update(prov)
        ds.attrs["title"] = f"CM SAF SEVIRI CPP collocated at {'point sites' if kind == 'points' else 'CML paths'}"
        p = out / f"{kind}.nc"
        _write(ds, p)
        res[f"{kind}_file"] = str(p)
        res[f"{kind}_shape"] = {k: int(v) for k, v in ds.sizes.items()}
    prof_dir = out / "parts" / "profiles"
    if cfg.cml_profile and prof_dir.exists():
        fs = []
        for s in man.scene:
            for ext in (".parquet", ".csv.gz"):
                f = prof_dir / (s[:-3] + ext)
                if f.exists():
                    fs.append(f)
                    break
        if fs:
            df = pd.concat([read_table(f) for f in fs])
            res["profiles_file"] = str(write_table(df, out / "cml_profiles"))
    return res


def has_parquet() -> bool:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            pass
    return False


def write_table(df: pd.DataFrame, stem: Path) -> Path:
    """Parquet when pyarrow/fastparquet is installed (extra ``[parquet]``), otherwise gzip CSV - never fail on it."""
    if has_parquet():
        p = stem.with_name(stem.name + ".parquet")
        df.to_parquet(p, index=False)
    else:
        p = stem.with_name(stem.name + ".csv.gz")
        df.to_csv(p, index=False)
    return p


def read_table(p: Path) -> pd.DataFrame:
    if str(p).endswith(".parquet"):
        return pd.read_parquet(p)
    return pd.read_csv(p, parse_dates=["time"])
