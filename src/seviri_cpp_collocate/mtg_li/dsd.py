"""1-min DSD from DISDRODB, made with a pinned disdrodb (default 0.5.2) in its own virtual environment.

disdrodb runs as a subprocess with an isolated HOME, so its ``~/.config_disdrodb.yml`` never touches the user's own
configuration. Per station: download raw (DISDRODB's own downloader) -> optionally delete raw files whose name dates
them before ``prune_before`` -> L0 -> L1 -> L2E at 1MIN only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import xarray as xr

DISDRODB_VERSION = "0.5.2"
METADATA_REPO = "https://github.com/ltelab/DISDRODB-METADATA"

_DRIVER = r'''
import json, os, re, sys, glob, datetime as dt
cfg = json.loads(sys.argv[1])
import disdrodb
from disdrodb.configs import define_configs
define_configs(data_archive_dir=cfg["data_archive_dir"], metadata_archive_dir=cfg["metadata_archive_dir"],
               products_configs_dir=cfg["products_configs_dir"])
from disdrodb import download_station
from disdrodb.routines.wrappers import run_l0_station, run_l1_station, run_l2e_station
kw = dict(data_source=cfg["data_source"], campaign_name=cfg["campaign_name"], station_name=cfg["station_name"],
          data_archive_dir=cfg["data_archive_dir"], metadata_archive_dir=cfg["metadata_archive_dir"])
from disdrodb.api.path import define_station_dir
raw = define_station_dir(product="RAW", data_source=cfg["data_source"], campaign_name=cfg["campaign_name"],
                         station_name=cfg["station_name"], data_archive_dir=cfg["data_archive_dir"])
def stage(name):
    print(json.dumps({"stage": name, "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}), flush=True)
# metadata written for newer disdrodb versions: make this station's file valid for the pinned version (private copy)
from disdrodb.api.path import define_metadata_filepath
from disdrodb.metadata.standards import METADATA_KEYS
from disdrodb.utils.yaml import read_yaml, write_yaml
mpath = define_metadata_filepath(data_source=cfg["data_source"], campaign_name=cfg["campaign_name"],
                                 station_name=cfg["station_name"], metadata_archive_dir=cfg["metadata_archive_dir"])
md = read_yaml(mpath)
extra = [k for k in md if k not in METADATA_KEYS]
missing = [k for k in METADATA_KEYS if k not in md]
if extra or missing:
    if not os.path.exists(mpath + ".orig"):
        import shutil; shutil.copy2(mpath, mpath + ".orig")
    md = {k: v for k, v in md.items() if k in METADATA_KEYS}
    md.update({k: "" for k in missing})
    write_yaml(md, mpath, sort_keys=False)
    stage(f"metadata made {disdrodb.__version__}-compatible: dropped {extra}, added empty {missing}")
if not (os.path.isdir(raw) and any(os.scandir(raw))):
    stage("download"); download_station(**kw, force=False)
if cfg.get("prune_before"):
    cut = dt.date.fromisoformat(cfg["prune_before"]); n_del = 0
    # dates in folder or file names: 2024/11/11/..., 2024-11-11, 2024_11_11, 20241111, 2024111118 (with hour), 2024-11
    pats = [(re.compile(r"(?<!\d)(20\d{2})[-_/]?(0[1-9]|1[0-2])[-_/]?(0[1-9]|[12]\d|3[01])(?=\D|\d{2}(?!\d)|\d{4}(?!\d)|\d{6}(?!\d)|$)"), 3),
            (re.compile(r"(?<!\d)(20\d{2})[-_/](0[1-9]|1[0-2])(?!\d)"), 2)]
    for p in glob.glob(os.path.join(raw, "**", "*"), recursive=True):
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, raw).replace(os.sep, "/")
        d = None
        for rx, n in pats:
            m = list(rx.finditer(rel))
            if m:
                g = m[0].groups()
                d = dt.date(int(g[0]), int(g[1]), int(g[2])) if n == 3 else (
                    dt.date(int(g[0]) + (int(g[1]) == 12), int(g[1]) % 12 + 1, 1) - dt.timedelta(days=1))
                break
        if d is not None and d < cut:
            os.remove(p); n_del += 1
    stage(f"pruned {n_del} raw files dated before {cut}")
common = dict(force=cfg.get("force", False), verbose=False, parallel=cfg.get("parallel", False), **kw)
stage("L0"); run_l0_station(**common)
stage("L1"); run_l1_station(**common)
stage("L2E"); run_l2e_station(**common)
stage("done")
'''


def ensure_env(env_dir, version: str = DISDRODB_VERSION, python: str | None = None, log=print) -> str:
    """Create ``env_dir`` (venv) with disdrodb==version if needed; return its python executable."""
    env_dir = Path(env_dir)
    py = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        subprocess.run([python or sys.executable, "-m", "venv", str(env_dir)], check=True)
    ok = subprocess.run([str(py), "-c", f"import disdrodb,sys; sys.exit(0 if disdrodb.__version__=='{version}' else 1)"],
                        capture_output=True)
    if ok.returncode != 0:
        log(f"installing disdrodb=={version} into {env_dir} ...")
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], check=True)
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", f"disdrodb=={version}"], check=True)
    return str(py)


def ensure_metadata_archive(dest, ref: str | None = None, log=print) -> str:
    """Clone (or reuse) the DISDRODB metadata archive; returns ``<dest>/DISDRODB``."""
    import shutil

    dest = Path(dest)
    if not (dest / "DISDRODB").exists():
        if shutil.which("git"):
            subprocess.run(["git", "clone", "--depth", "1", METADATA_REPO, str(dest)], check=True)
            if ref:
                subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", ref], check=True)
                subprocess.run(["git", "-C", str(dest), "checkout", ref], check=True)
        else:  # no git: GitHub archive zip of the branch/commit
            import io
            import urllib.request
            import zipfile
            url = f"{METADATA_REPO}/archive/{ref or 'refs/heads/main'}.zip"
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=600).read()))
            top = z.namelist()[0].split("/")[0]
            tmp = dest.with_name(dest.name + ".unzip")
            z.extractall(tmp)
            shutil.move(str(tmp / top), str(dest))
            shutil.rmtree(tmp, ignore_errors=True)
            (dest / "SOURCE.txt").write_text(url + "\n")
    head = ""
    if (dest / ".git").exists() and shutil.which("git"):
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    src = head or ((dest / "SOURCE.txt").read_text().strip() if (dest / "SOURCE.txt").exists() else "?")
    log(f"DISDRODB metadata archive {dest} at {src}")
    return str(dest / "DISDRODB")


def write_products_config(python: str, dest, resolutions=("1MIN",)) -> str:
    """Copy disdrodb's default product configs to ``dest`` and set L1/L2E ``temporal_resolutions`` to ``resolutions``."""
    dest = Path(dest)
    if not dest.exists():
        code = ("import disdrodb, os, shutil, sys; "
                "shutil.copytree(os.path.join(disdrodb.package_dir, 'etc', 'products'), sys.argv[1])")
        subprocess.run([python, "-c", code, str(dest)], check=True)
    line = "temporal_resolutions: [" + ", ".join(f'"{r}"' for r in resolutions) + "]"
    for f in list(dest.glob("L1/**/*.yaml")) + list(dest.glob("L2E/**/*.yaml")):
        txt = f.read_text(encoding="utf-8")
        if "temporal_resolutions" in txt:
            f.write_text(re.sub(r"(?m)^temporal_resolutions:.*$", line, txt), encoding="utf-8")
    return str(dest)


def run_station(python: str, home: str, data_archive_dir: str, metadata_archive_dir: str, products_configs_dir: str,
                data_source: str, campaign_name: str, station_name: str, prune_before: str | None = None,
                parallel: bool = False, force: bool = False, log_file=None, timeout: int | None = None) -> dict:
    """Run download -> L0 -> L1 -> L2E (1MIN) for one station in the disdrodb environment. Returns status/stages.

    ``home`` is a parent folder: each station gets its own HOME below it. disdrodb rewrites ``~/.config_disdrodb.yml``
    in ``define_configs`` and reads it on ``import disdrodb``; with a shared HOME, stations run in parallel read each
    other's half-written file (``AttributeError: 'NoneType' object has no attribute 'items'``).
    A station with products from an earlier, failed attempt but no L2E 1MIN is reprocessed with ``force=True``
    (disdrodb refuses existing product folders otherwise); raw data are never deleted by this.
    """
    home = Path(home) / f"{data_source}__{campaign_name}__{station_name}"
    home.mkdir(parents=True, exist_ok=True)
    partial = list(Path(data_archive_dir).glob(f"V*/{data_source}/{campaign_name}/*/{station_name}"))
    if partial and not l2e_1min_files(data_archive_dir, data_source, campaign_name, station_name):
        force = True
    cfg = dict(data_archive_dir=str(data_archive_dir), metadata_archive_dir=str(metadata_archive_dir),
               products_configs_dir=str(products_configs_dir), data_source=data_source, campaign_name=campaign_name,
               station_name=station_name, prune_before=prune_before, parallel=parallel, force=force)
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), PYTHONNOUSERSITE="1",
               PATH=str(Path(python).parent) + os.pathsep + os.environ.get("PATH", ""),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([python, "-c", _DRIVER, json.dumps(cfg)], env=env, capture_output=True, text=True, timeout=timeout)
    stages = [json.loads(l)["stage"] for l in r.stdout.splitlines() if l.startswith('{"stage"')]
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n===== {data_source}/{campaign_name}/{station_name} rc={r.returncode}\n{r.stdout[-20000:]}\n"
                    f"{r.stderr[-20000:]}\n")
    # disdrodb's CLI stages print errors but do not fail: success = L2E 1MIN files exist
    rc, err = r.returncode, ""
    errs = [l for l in (r.stdout + "\n" + r.stderr).splitlines() if re.match(r"^\w*(Error|Exception)\b", l.strip())]
    if rc == 0 and not l2e_1min_files(data_archive_dir, data_source, campaign_name, station_name):
        rc = 2
    if rc:
        err = (errs[-1] if errs else (r.stderr.strip().splitlines() or ["no L2E 1MIN produced"])[-1])[:300]
    return dict(station=f"{data_source}/{campaign_name}/{station_name}", returncode=rc, stages=stages, error=err,
                errors_seen=len(errs))


def l2e_1min_files(data_archive_dir, data_source, campaign_name, station_name) -> list[Path]:
    root = Path(data_archive_dir)
    cands = list(root.glob(f"V*/{data_source}/{campaign_name}/L2E/{station_name}/1MIN/**/*.nc"))
    return sorted(cands)


def load_l2e(files) -> xr.Dataset:
    dss = [xr.open_dataset(f, engine="netcdf4", decode_timedelta=False).load() for f in files]
    for d in dss:
        d.close()
    ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal", compat="override", join="outer")
    ds = ds.sortby("time")
    return ds.isel(time=~pd.Index(ds.time.values).duplicated(keep="first"))


VELOCITY_METHOD = "theoretical_velocity"   # disdrodb L2E: R, Nt, Z, ... per velocity_method; the archive uses theoretical


def time_series(ds: xr.Dataset, var: str = "R", velocity_method: str = VELOCITY_METHOD):
    """``var`` as a 1-D (time) array: picks ``velocity_method`` if the variable has that dimension."""
    da = ds[var]
    if "velocity_method" in da.dims:
        vm = da["velocity_method"].values.astype(str)
        da = da.sel(velocity_method=velocity_method) if velocity_method in vm else da.isel(velocity_method=0)
    extra = [d for d in da.dims if d != "time"]
    return (da.max(extra) if extra else da).values


def l2e_summary(files, start=None, r_min: float = 0.1, var: str = "R") -> dict:
    """Light pass over L2E files (time + ``var`` only): minutes, first/last time and rain days from ``start``."""
    times, vals = [], []
    for f in files:
        with xr.open_dataset(f, engine="netcdf4", decode_timedelta=False) as d:
            times.append(pd.DatetimeIndex(d.time.values))
            vals.append(time_series(d, var) if var in d else pd.Series(1.0, index=range(d.sizes["time"])).to_numpy())
    if not times:
        return dict(minutes=0, first=None, last=None, rain_days=[])
    t = times[0].append(times[1:]) if len(times) > 1 else times[0]
    v = pd.Series(pd.concat([pd.Series(x) for x in vals], ignore_index=True).to_numpy(), index=t)
    v = v[~v.index.duplicated()]
    if start is not None:
        v = v[v.index >= pd.Timestamp(start)]
    days = pd.DatetimeIndex(v.index[v.to_numpy() >= r_min]).normalize().unique().sort_values()
    return dict(minutes=int(len(v)), first=v.index.min() if len(v) else None, last=v.index.max() if len(v) else None,
                rain_days=list(days))


def rain_days(l2e: xr.Dataset, start=None, r_min: float = 0.1, var: str = "R") -> list[pd.Timestamp]:
    """UTC days with at least one minute of ``var`` >= r_min (optionally from ``start``)."""
    t = pd.DatetimeIndex(l2e.time.values)
    ok = (time_series(l2e, var) >= r_min) if var in l2e else pd.notna(t)
    days = pd.DatetimeIndex(t[ok]).normalize().unique()
    if start is not None:
        days = days[days >= pd.Timestamp(start)]
    return list(days.sort_values())
