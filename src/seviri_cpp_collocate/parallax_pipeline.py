"""CPP + CTX order pipeline with the CTH parallax correction.

For a set of CM SAF orders (CLAAS-3 ``CPPin`` cloud class and ``CTXin`` cloud-top height, ordered as separate date
windows), :func:`run`

1. downloads every TAR of every order that is ready on the server into ``raw_dir/<ORDER>/<tar>`` (parallel byte
   ranges, resumable; MD5, every TAR header and every HDF5 chunk verified). Orders that are not ready yet (HTTP 404)
   are skipped and picked up by the next run. A raw TAR is removed only by :func:`retire_tars`, after its site-window
   crops (:mod:`seviri_cpp_collocate.crops`) are checked; it is then listed in ``<order>/retired.csv`` and counts as
   downloaded, so it is never fetched again;
2. indexes the members of every local TAR (``<tar>.members.csv``, header walk) and pairs each CPP scene with the CTX
   scene of the same nominal time;
3. processes a CPP TAR once every scene in it has its CTX scene, or once the CTX orders covering its dates are complete
   (scenes that then still lack CTX are recorded in ``missing_ctx.csv`` and not extracted; if their CTX arrives later,
   they are processed then and listed in ``resolved_ctx.csv``). An order folder without TARs yet is not complete. The
   CPP and CTX members
   are copied to scratch, :func:`seviri_cpp_collocate.extract` runs with ``parallax='cth'`` on all CPUs (several TARs
   per call), and the scratch copies are removed. Output per scene: the corrected class (``cph_ext``), the
   uncorrected class (``cph_ext_native``), ``parallax_status``, ``cth_m``, ``parallax_shift_km`` ...
4. assembles ``results_dir/parallax_cth/points.nc`` from all processed scenes (:func:`assemble`).

Downloads and processing overlap. Re-running skips everything already done. Credentials come from the caller's
session (``~/.netrc`` or a getpass prompt) and are never written or logged.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .cmsaf import orders as _orders
from .cmsaf.download import download_tar, extract_members_from_tar, read_manifest
from .cmsaf.sources import local_source
from .cmsaf.tar_index import parse_scene_name, walk_tar
from .resources import detect

CONFIG = "parallax_cth"
PCOLS = ["utc", "order", "tar", "stage", "n_scenes", "n_missing_ctx", "seconds", "note"]
_LOCK = threading.Lock()


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class _Log:
    def __init__(self, results: Path, echo=print):
        self.p = results / "parallax_pipeline.log"
        self.echo = echo

    def __call__(self, msg):
        line = f"{_now()} {msg}"
        with _LOCK:
            with open(self.p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if self.echo:
            self.echo(line)


def read_orders(orders_csv) -> pd.DataFrame:
    """Order table with ``order_id, product (CPP|CTX), begin, end`` (dates, inclusive)."""
    o = pd.read_csv(orders_csv, dtype=str)
    miss = {"order_id", "product", "begin", "end"} - set(o.columns)
    if miss:
        raise ValueError(f"{orders_csv}: missing columns {sorted(miss)}")
    o["product"] = o["product"].str.upper()
    bad = set(o["product"]) - {"CPP", "CTX"}
    if bad:
        raise ValueError(f"unknown products {bad}; expected CPP or CTX")
    o["begin"], o["end"] = pd.to_datetime(o.begin), pd.to_datetime(o.end)
    return o.sort_values(["begin", "product"]).reset_index(drop=True)


def is_server_order(order_id: str) -> bool:
    """CM SAF order ids start with ORD; any other id (e.g. HELD_...) is data we already hold."""
    return str(order_id).upper().startswith("ORD")


def add_held_tars(raw_dir, order_id: str, tars, log=print) -> pd.DataFrame:
    """Register TARs we already hold (e.g. copied from Google Drive) as a local "order" ``raw_dir/<order_id>/``.

    ``order_id`` must not start with ORD (it is never asked from CM SAF). The TARs must already be in that folder.
    Each one is read in full (every member header walked; members cached as for downloaded TARs) and recorded as
    verified in the folder's download manifest and ``tars.csv``. Add a row ``order_id, product, begin, end`` to the
    order file so the pipeline pairs its scenes with CTX like any other order. Returns the member table.
    """
    from .cmsaf.download import append_manifest
    if is_server_order(order_id):
        raise ValueError("a held order id must not start with ORD")
    od = Path(raw_dir) / order_id
    known = _read_tars(od / "tars.csv")
    out = []
    for t in tars:
        p = od / Path(t).name
        if not p.is_file():
            raise FileNotFoundError(p)
        mem = tar_members(p)                                   # walks every header: a truncated TAR fails here
        if mem.empty:
            raise ValueError(f"{p}: no CLAAS-3 scene members")
        size = p.stat().st_size
        append_manifest(od, [dict(file=p.name, kind="tar", tar=p.name, size_bytes=size, status="ok")])
        known = pd.concat([known[known.tar != p.name], pd.DataFrame([dict(tar=p.name, size_bytes=size)])])
        mem["tar"] = p.name
        out.append(mem)
        if log:
            log(f"{order_id}/{p.name}: {len(mem)} scenes registered ({size / 2**30:.2f} GiB)")
    _write_csv_atomic(known, od / "tars.csv")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------------------------------------------------ download
def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV via a temporary file and a rename, so a reader never sees it half written."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _read_tars(path: Path) -> pd.DataFrame:
    """An order's ``tars.csv``; empty if missing or empty (2026-12-12: the processing job read it while the
    downloader was rewriting it in place and stopped with EmptyDataError)."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=["tar", "size_bytes"])


def _verified(order_dir: Path) -> dict:
    """{tar: size} of TARs whose download manifest says ok and whose file is present with that size."""
    m = read_manifest(order_dir)
    if m.empty:
        return {}
    m = m[(m.kind == "tar") & (m.status == "ok")].drop_duplicates("tar", keep="last")
    out = {}
    for r in m.itertuples():
        p = order_dir / r.tar
        if p.exists() and p.stat().st_size == int(r.size_bytes):
            out[r.tar] = int(r.size_bytes)
    return out


RETIRED = "retired.csv"


def _retired(order_dir: Path) -> dict:
    """{tar: size} of TARs removed after their crops were checked (see :func:`retire_tars`)."""
    p = Path(order_dir) / RETIRED
    if not p.exists():
        return {}
    r = pd.read_csv(p, dtype={"tar": str})
    return {t: int(s) for t, s in zip(r.tar, r.size_bytes)}


def listing(order_table: pd.DataFrame, raw_dir: Path, session, log, quiet: bool = False) -> pd.DataFrame:
    """Server listing of every order (404 -> not ready). Returns rows order, product, tar, size_bytes, local_ok.

    ``quiet``: one summary line for the orders that are not ready instead of one line per order. The list of those
    orders is in ``result.attrs["not_ready"]``.
    """
    rows, missing = [], []
    for o in order_table.itertuples():
        if not is_server_order(o.order_id):
            continue   # data we already hold (see add_held_tars), never asked from the server
        od = raw_dir / o.order_id
        try:
            t = _orders.list_order(o.order_id, session)
        except Exception as e:  # noqa: BLE001  (not ready -> HTTP 404)
            missing.append(o.order_id)
            if not quiet:
                log(f"{o.order_id} ({o.product} {o.begin:%Y-%m-%d}..{o.end:%Y-%m-%d}): not on the server ({str(e)[:100]})")
            continue
        od.mkdir(parents=True, exist_ok=True)
        _write_csv_atomic(t, od / "tars.csv")
        ok = {**_retired(od), **_verified(od)}
        for r in t.itertuples():
            rows.append(dict(order=o.order_id, product=o.product, begin=o.begin, tar=r.tar,
                             size_bytes=int(r.size_bytes), local_ok=ok.get(r.tar) == int(r.size_bytes)))
    if quiet and missing:
        log(f"not on the server yet: {', '.join(missing)}")
    out = pd.DataFrame(rows, columns=["order", "product", "begin", "tar", "size_bytes", "local_ok"])
    out.attrs["not_ready"] = missing
    return out


def _order_complete(raw_dir: Path, order: str) -> bool:
    t = _read_tars(raw_dir / order / "tars.csv")
    if t.empty:   # the server lists an order folder before its TARs are there (status "Transfering")
        return False
    ok = {**_retired(raw_dir / order), **_verified(raw_dir / order)}
    return all(ok.get(r.tar) == int(r.size_bytes) for r in t.itertuples())


# ------------------------------------------------------------------------------------------------ indexing
def tar_members(tar_path: Path) -> pd.DataFrame:
    """Scene members of a local TAR (cached in ``<tar>.members.csv``)."""
    cache = tar_path.with_name(tar_path.name + ".members.csv")
    if cache.exists() and cache.stat().st_mtime >= tar_path.stat().st_mtime:
        return pd.read_csv(cache, parse_dates=["nominal_time"])
    rows = []
    for m in walk_tar(local_source(tar_path)):
        info = parse_scene_name(m.basename)
        if info and m.basename.endswith(".nc"):
            rows.append(dict(member=m.name, basename=m.basename, product=info["product"],
                             nominal_time=pd.Timestamp(info["nominal_time"]), size=m.size))
    df = pd.DataFrame(rows, columns=["member", "basename", "product", "nominal_time", "size"])
    tmp = cache.with_name(cache.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, cache)
    return df


def scene_index(raw_dir: Path, order_table: pd.DataFrame) -> pd.DataFrame:
    """All scenes in the verified local TARs of the given orders."""
    out = []
    for o in order_table.itertuples():
        od = raw_dir / o.order_id
        for tar in sorted(_verified(od)):
            d = tar_members(od / tar)
            d["order"], d["tar"] = o.order_id, tar
            out.append(d)
    cols = ["member", "basename", "product", "nominal_time", "size", "order", "tar"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


# ------------------------------------------------------------------------------------------------ processing
def _processed(results: Path) -> set:
    p = results / "parallax_manifest.csv"
    if not p.exists():
        return set()
    m = pd.read_csv(p, dtype=str)
    m = m[m.stage != "retry_failed"]
    last = m.groupby("tar").tail(1)
    return set(last.loc[last.stage == "processed", "tar"])


def _record(results: Path, **kw):
    p = results / "parallax_manifest.csv"
    row = {c: kw.get(c, "") for c in PCOLS}
    row["utc"] = _now()
    with _LOCK:
        pd.DataFrame([row], columns=PCOLS).to_csv(p, mode="a", header=not p.exists(), index=False)


def plan_processing(raw_dir: Path, results: Path, order_table: pd.DataFrame):
    """Which CPP TARs can be processed now. Returns (ready, waiting) lists of dicts."""
    idx = scene_index(raw_dir, order_table)
    cpp = idx[idx["product"] == "CPP"]
    ctx = idx[idx["product"] == "CTX"].drop_duplicates("nominal_time").set_index("nominal_time")
    ctx_orders = order_table[order_table["product"] == "CTX"]
    complete = {o: _order_complete(raw_dir, o) for o in ctx_orders.order_id}
    done = _processed(results)
    ready, waiting = [], []
    for (order, tar), g in cpp.groupby(["order", "tar"]):
        if tar in done:
            continue
        has = g.nominal_time.isin(ctx.index)
        lacking = g[~has]
        final = True
        held = not is_server_order(order)
        for day in sorted(set(lacking.nominal_time.dt.normalize())):
            cover = ctx_orders[(ctx_orders.begin <= day) & (ctx_orders.end >= day)]
            if cover.empty and held:
                # a held TAR (e.g. copied from Drive) also holds days we never ordered CTX for: do not wait for
                # them; their scenes go to missing_ctx.csv and are processed if a CTX order for them comes later
                continue
            if cover.empty or not all(complete[o] for o in cover.order_id):
                final = False
                break
        item = dict(order=order, tar=tar, cpp=g, ctx=ctx.loc[g.nominal_time[has]], n_missing=int((~has).sum()),
                    missing=lacking)
        (ready if final else waiting).append(item)
    # scenes of processed TARs that had no CTX then (e.g. the CTX order was still being transferred) and have it now
    miss = _missing_open(results) if done else None
    if miss is not None and len(miss):
        for (order, tar), mm in miss.groupby(["order", "tar"]):
            if tar not in done:
                continue
            g = cpp[(cpp.order == order) & (cpp.tar == tar) & cpp.basename.isin(set(mm.basename))]
            g = g[g.nominal_time.isin(ctx.index)]
            if len(g):
                ready.append(dict(order=order, tar=tar, key=f"{tar}#ctx-retry:{g.basename.iloc[0]}:{len(g)}", cpp=g,
                                  ctx=ctx.loc[g.nominal_time], n_missing=0, missing=g.iloc[:0], retry=True))
    return ready, waiting


def _missing_open(results: Path) -> pd.DataFrame:
    """Scenes recorded in missing_ctx.csv that were not processed later (resolved_ctx.csv)."""
    p = results / "missing_ctx.csv"
    if not p.exists():
        return pd.DataFrame(columns=["order", "tar", "basename", "nominal_time"])
    m = pd.read_csv(p, dtype=str)
    r = results / "resolved_ctx.csv"
    if r.exists():
        m = m[~m.basename.isin(set(pd.read_csv(r, dtype=str).basename))]
    return m.drop_duplicates("basename")


def _unpack_one(job):
    """Copy one member out of a raw TAR and verify it (worker-process entry point)."""
    tar, dest, member = job
    return [str(p) for p in extract_members_from_tar(Path(tar), Path(dest), [member])]


def _process_batch(batch, raw_dir: Path, results: Path, scratch: Path, points, workers, log, extract_kw,
                   cth_variable: str = "cth"):
    from .api import extract
    from .extraction.cth import CTHDirectory
    t0 = time.time()
    sc = scratch / f"batch_{os.getpid()}_{int(t0)}"
    cpp_dir, ctx_dir = sc / "cpp", sc / "ctx"
    try:
        # copy the members out of the raw TARs and verify them (HDF5 chunk checksums) on all CPUs at once: done one
        # by one this took ~2 s per member and left the CPUs idle
        jobs = []
        for it in batch:
            names = list(it["cpp"].member[it["cpp"].nominal_time.isin(it["ctx"].index)])
            jobs += [(raw_dir / it["order"] / it["tar"], cpp_dir, n) for n in names]
            for (o, t), g in it["ctx"].groupby(["order", "tar"]):
                jobs += [(raw_dir / o / t, ctx_dir, n) for n in g.member]
        nthreads = max(1, min(len(jobs), detect()["cpus"]))
        if nthreads == 1:
            paths = [_unpack_one(j) for j in jobs]
        else:   # processes, not threads: the HDF5 chunk verification is mostly Python and holds the GIL
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
            # map the installed package function directly (no function of this module is pickled), so the
            # workers also work when this module is loaded from a file next to an older installed package
            with ProcessPoolExecutor(nthreads, mp_context=ctx) as ex:
                paths = list(ex.map(extract_members_from_tar, [j[0] for j in jobs], [j[1] for j in jobs],
                                    [[j[2]] for j in jobs], chunksize=max(1, len(jobs) // (4 * nthreads))))
            paths = [[str(q) for q in ps] for ps in paths]
        scenes = sorted(str(q) for ps, j in zip(paths, jobs) if j[1] == cpp_dir for q in ps)
        t_unpack = time.time() - t0
        if scenes:
            src = CTHDirectory(ctx_dir, variable=cth_variable, reference=extract_kw.get("cth_reference", "sea_level"))
            s = extract(scenes, results / CONFIG, points=points, parallax="cth", cth_source=src, workers=workers,
                        log=lambda *a: None, assemble=False, **extract_kw)
            if s["failed"]:
                raise RuntimeError(f"failed scenes {s['failed'][:3]} (of {len(s['failed'])})")
        sec = round(time.time() - t0)
        for it in batch:
            if it["n_missing"]:
                mp = results / "missing_ctx.csv"
                m = it["missing"][["order", "tar", "basename", "nominal_time"]]
                with _LOCK:
                    m.to_csv(mp, mode="a", header=not mp.exists(), index=False)
            if it.get("retry"):
                rp = results / "resolved_ctx.csv"
                with _LOCK:
                    it["cpp"][["order", "tar", "basename", "nominal_time"]].to_csv(rp, mode="a", header=not rp.exists(),
                                                                                  index=False)
            _record(results, order=it["order"], tar=it["tar"], stage="processed", n_scenes=len(it["cpp"]) - it["n_missing"],
                    n_missing_ctx=it["n_missing"], seconds=sec, note="CTX arrived later" if it.get("retry") else "")
        log(f"processed {len(batch)} CPP TARs, {len(scenes)} scenes with CTX in {sec} s "
            f"({len(scenes) / max(sec, 1):.2f} scenes/s; unpack+verify {t_unpack:.0f} s on {nthreads} processes)")
        return len(scenes)
    except Exception as e:  # noqa: BLE001
        for it in batch:   # a failed retry keeps the TAR processed (its other scenes are done)
            _record(results, order=it["order"], tar=it["tar"], stage="retry_failed" if it.get("retry") else "failed",
                    note=f"{type(e).__name__}: {e}"[:300])
        log(f"FAILED batch {[it['tar'] for it in batch]}: {traceback.format_exc()[-800:]}")
        return 0
    finally:
        shutil.rmtree(sc, ignore_errors=True)   # scratch copies only; the raw TARs stay in raw_dir


_LOCKS = {}


def _lock(path: Path):
    """Exclusive lock for this process (two runs on one folder would download the same TARs twice)."""
    if str(path) in _LOCKS:
        return
    fh = open(path, "a+")
    try:
        import fcntl
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise RuntimeError(f"another run is already using {path.parent}; stop that kernel first") from None
    except ImportError:  # Windows: no fcntl
        pass
    _LOCKS[str(path)] = fh


def run(orders_csv, points, raw_dir, results_dir, scratch_dir=None, session=None, tar_parallel: int = 4,
        connections: int = 8, workers="auto", download: bool = True, process: bool = True,
        scenes_per_batch=None, cth_variable: str = "cth", wait_for_orders: bool = False,
        relist_minutes: float = 20.0, max_wait_hours: float = 72.0, keep_waiting: bool = False, log=print,
        **extract_kw) -> dict:
    """Download (keep raw) and process CPP+CTX orders with the CTH parallax correction. See the module docstring.

    ``points``: CSV or table ``site_id, latitude, longitude[, altitude_m]``. ``scenes_per_batch``: CPP scenes per
    extraction call (default 4 x CPUs, so every CPU stays busy). ``cth_variable``: height variable in the CTX files.
    ``wait_for_orders``: keep running and ask the server again every ``relist_minutes`` until every order is ready
    and downloaded (at most ``max_wait_hours``). With ``download=False`` it keeps watching the raw folder instead
    and processes TARs as other runs download them. One downloading and one processing run at a time per results
    folder (lock files), so downloads (needs the CM SAF login) and processing (no login) can run as two processes.
    The order file is read again whenever it changes. ``keep_waiting=True`` (with ``wait_for_orders``): do not stop
    when every order is done; keep waiting for orders added to the file until ``max_wait_hours``.
    Extra keywords go to ExtractConfig.
    """
    raw, results = Path(raw_dir), Path(results_dir)
    raw.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    scratch = Path(scratch_dir or os.environ.get("SCRATCHDIR") or os.environ.get("TMPDIR") or "/tmp") / "cpp_parallax"
    scratch.mkdir(parents=True, exist_ok=True)
    L = _Log(results, log)
    if download:
        _lock(results / ".parallax_download.lock")
    if process:
        _lock(results / ".parallax_process.lock")
    ot = read_orders(orders_csv)
    # the order file is read again when it changes, so orders added while the run goes on are picked up
    src = Path(orders_csv) if isinstance(orders_csv, (str, Path)) else None
    seen = {"mtime": src.stat().st_mtime if src else None}

    def orders_now():
        nonlocal ot
        if src is not None:
            try:
                mt = src.stat().st_mtime
                if mt != seen["mtime"]:
                    new = read_orders(src)
                    added = sorted(set(new.order_id) - set(ot.order_id))
                    ot, seen["mtime"] = new, mt
                    if added:
                        L(f"order file changed: {len(added)} new orders ({', '.join(added)})")
            except Exception as e:  # noqa: BLE001  (half-written file: keep the old table, try again next cycle)
                L(f"order file not read again: {str(e)[:200]}")
        return ot
    res = detect()
    cpus = res["cpus"]
    per_batch = int(scenes_per_batch or 4 * cpus)
    L(f"CPUs {cpus} ({res['sources']['cpus']}), memory {res['available_mb'] / 1024:.0f} GiB; raw {raw}; "
      f"results {results}; scratch {scratch}")
    summary = dict(downloaded=0, download_failed=[], scenes_processed=0)
    t_run = time.time()
    dl_done = threading.Event()
    if download:
        if session is None:
            raise PermissionError("download=True needs a CM SAF session (seviri_cpp_collocate.cmsaf.auth.make_session)")
        def fetch(r):
            t0 = time.time()
            try:
                rec = download_tar(session, _orders.order_url(r.order) + r.tar, raw / r.order, workers=connections,
                                   verify_members=True)
                if rec["status"] != "ok" or rec["size_bytes"] != r.size_bytes:
                    raise IOError(f"verification: {rec['status']} size {rec['size_bytes']} vs {r.size_bytes}")
                tar_members(raw / r.order / r.tar)
                summary["downloaded"] += 1
                L(f"{r.order}/{r.tar} ({r.product}): {r.size_bytes / 2**30:.2f} GiB verified, "
                  f"{r.size_bytes / max(time.time() - t0, 1) / 1e6:.0f} MB/s, md5 {rec['md5']}")
            except Exception as e:  # noqa: BLE001
                summary["download_failed"].append(f"{r.order}/{r.tar}")
                L(f"FAILED download {r.order}/{r.tar}: {str(e)[:300]}")

        def downloader():
            """Ask the server again every ``relist_minutes`` (when ``wait_for_orders``): orders that become ready
            while the run is going are downloaded too. Stops when every order is on the server and downloaded, or
            after ``max_wait_hours``. A failed TAR is tried up to 3 times."""
            attempts, futs = {}, {}
            t_start = time.time()
            try:
                with ThreadPoolExecutor(tar_parallel) as ex:
                    first = True
                    while True:
                        lst = listing(orders_now(), raw, session, L, quiet=not first)
                        # astype(bool): with no ready order the column is empty object dtype, and ~ of it would
                        # select columns instead of rows (KeyError 'begin')
                        todo = lst[~lst.local_ok.astype(bool)].sort_values(["begin", "product", "tar"])
                        new = [r for r in todo.itertuples() if (r.order, r.tar) not in futs or
                               (futs[(r.order, r.tar)].done() and attempts.get((r.order, r.tar), 0) < 3)]
                        if first or new:
                            L(f"server: {len(lst)} TARs in {lst.order.nunique()} ready orders "
                              f"({lst.size_bytes.sum() / 2**30:,.0f} GiB); to download {len(todo)} "
                              f"({todo.size_bytes.sum() / 2**30:,.0f} GiB), {len(new)} new; free in raw dir "
                              f"{shutil.disk_usage(raw).free / 2**30:,.0f} GiB")
                        for r in new:
                            k = (r.order, r.tar)
                            attempts[k] = attempts.get(k, 0) + 1
                            futs[k] = ex.submit(fetch, r)
                        first = False
                        not_ready = lst.attrs.get("not_ready", [])
                        pending = [f for f in futs.values() if not f.done()]
                        if not wait_for_orders or (not keep_waiting and not not_ready and not pending and not new):
                            for f in pending:
                                f.result()
                            break
                        if (time.time() - t_start) / 3600 > max_wait_hours:
                            L(f"stopped waiting after {max_wait_hours} h; still not ready: {', '.join(not_ready)}")
                            for f in pending:
                                f.result()
                            break
                        t_next = time.time() + relist_minutes * 60
                        while time.time() < t_next and (keep_waiting or not_ready or
                                                        any(not f.done() for f in futs.values())):
                            time.sleep(min(15.0, relist_minutes * 60))
            finally:
                dl_done.set()
        threading.Thread(target=downloader, daemon=True).start()
    else:
        dl_done.set()
    if process:
        tried = set()
        while True:
            finished = dl_done.is_set()
            ready, waiting = plan_processing(raw, results, orders_now())
            ready = [it for it in ready if it.get("key", it["tar"]) not in tried]
            if ready:
                batch, n = [], 0
                for it in ready:
                    batch.append(it)
                    n += len(it["cpp"])
                    if n >= per_batch:
                        break
                tried |= {it.get("key", it["tar"]) for it in batch}
                summary["scenes_processed"] += _process_batch(batch, raw, results, scratch, points, workers, L, extract_kw,
                                                              cth_variable)
                continue
            if finished and not download and wait_for_orders:
                # processing only (downloads run elsewhere, e.g. in the notebook): keep watching the raw folder
                all_here = all(_order_complete(raw, o) for o in orders_now().order_id)
                if (all_here and not waiting and not keep_waiting) or (time.time() - t_run) / 3600 > max_wait_hours:
                    summary["waiting_for_ctx"] = [f"{it['order']}/{it['tar']}" for it in waiting]
                    break
                time.sleep(min(120.0, relist_minutes * 60))
                tried -= {t for t in tried if t not in _processed(results)}   # retry failed batches later
                continue
            if finished:
                summary["waiting_for_ctx"] = [f"{it['order']}/{it['tar']}" for it in waiting]
                break
            dl_done.wait(60)
    else:
        dl_done.wait()
    summary["processed_tars_total"] = len(_processed(results))
    L(f"run finished: {json.dumps(summary, default=str)[:1500]}")
    (results / "parallax_run_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def assemble(points, results_dir, workers="auto", log=print, **extract_kw) -> dict:
    """Build ``results_dir/parallax_cth/points.nc`` from every processed scene (verified, atomic replace).

    The configuration digest of a part includes the package version, so a run continued with a newer version writes
    parts under a new digest. Parts of every digest are joined when they hold the same sites in the same order (the
    extraction code is unchanged since 0.2.2); a digest with other sites is left out and logged.
    """
    from .api import _targets
    from .extraction import engine
    from .extraction.run import RUN_MANIFEST_COLS, assemble_outputs, load_part
    od = Path(results_dir) / CONFIG
    m = pd.read_csv(od / "parts" / "manifest.csv", dtype=str).reindex(columns=RUN_MANIFEST_COLS)
    ok = m[m.status == "ok"].drop_duplicates("scene", keep="last")
    if ok.empty:
        return {}
    P, _ = _targets(points, None)
    cfg = engine.ExtractConfig(parallax="cth", **extract_kw)

    def sites(scene):
        with load_part(od / "parts" / "points" / scene) as d:
            return [str(s) for s in d.site_id.values]
    order = list(dict.fromkeys(ok.digest))            # first seen first
    ref = sites(ok[ok.digest == order[-1]].scene.iloc[0])
    use = [d for d in order if sites(ok[ok.digest == d].scene.iloc[0]) == ref]
    for d in set(order) - set(use):
        if log:
            log(f"left out {int((ok.digest == d).sum())} parts of digest {d}: other sites")
    scenes = sorted(ok.loc[ok.digest.isin(use), "scene"].unique())
    r = assemble_outputs(od, scenes, cfg, use, P, None, None, workers=workers, log=log)
    r["n_scenes"] = len(scenes)
    return r


def table(points_nc, rows=None, keep_all=False) -> pd.DataFrame:
    """Flat table (one row per site and scene) of corrected vs uncorrected class from an assembled points.nc.

    ``rows``: optional table ``site_id, slot_utc`` (15-min rain steps): keeps only scenes whose nominal time equals a
    slot (CLAAS-3 nominal times are the 15-min repeat-cycle starts).
    ``keep_all=True``: keeps every site and scene and adds a boolean column ``in_rows`` instead of filtering.
    """
    from .extraction.run import load_part
    ds = load_part(points_nc)
    keep = [v for v in ("cph_ext", "cph_ext_native", "parallax_status", "cth_m", "parallax_shift_km", "parallax_stable",
                        "parallax_n_consistent", "satellite_zenith_deg", "observation_time", "pixel_row", "pixel_col",
                        "native_row", "native_col") if v in ds]
    df = ds[keep].to_dataframe().reset_index()
    df = df.drop(columns=[c for c in ("site", "altitude_m", "position_uncertain") if c in df])
    df = df.rename(columns={"time": "slot_utc", "satellite_zenith_deg": "vza"})
    df["slot_utc"] = pd.to_datetime(df.slot_utc, utc=True)
    if rows is not None:
        r = pd.read_csv(rows, dtype={"site_id": str}) if isinstance(rows, (str, Path)) else rows.copy()
        r["slot_utc"] = pd.to_datetime(r.slot_utc, utc=True)
        if keep_all:
            r = r.assign(in_rows=True)
            df = df.merge(r, on=["site_id", "slot_utc"], how="left")
            df["in_rows"] = df.in_rows.fillna(False).astype(bool)
        else:
            df = df.merge(r, on=["site_id", "slot_utc"], how="inner")
    return df


# ------------------------------------------------------------------------------------------------ crops and raw removal
def crop_index(crop_dir) -> pd.DataFrame:
    """Every scene in every crop file under ``crop_dir`` (from the ``.manifest.csv`` written next to each file)."""
    from .crops import SUFFIX
    parts = []
    for m in sorted(Path(crop_dir).rglob("*" + SUFFIX + ".manifest.csv")):
        d = pd.read_csv(m, dtype=str)
        d["crop_path"] = str(m.with_name(m.name[:-len(".manifest.csv")]))
        parts.append(d)
    cols = ["crop_file", "source_order", "source_tar", "member", "scene", "product", "nominal_time", "size_bytes",
            "sha256", "product_version", "crop_digest", "n_vars", "crop_path"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def crop_raw_tar(raw_dir, order: str, tar: str, crop_dir, points, half: int = 20, scratch=None, workers=None,
                 log=print, boxes=None) -> Path:
    """Crop one verified raw TAR into ``crop_dir/<order>/<tar stem>.crop.h5`` (+ ``.manifest.csv``).

    ``boxes``: CML boxes (:func:`.crops.cml_box`, :func:`.crops.load_boxes`) kept for scenes in their periods."""
    from .api import _targets
    from .crops import SUFFIX, crop_tar
    P, _ = _targets(points, None)
    out = Path(crop_dir) / order / (Path(tar).stem + SUFFIX)
    man = crop_tar(Path(raw_dir) / order / tar, out, P, half=half, scratch=scratch, workers=workers, order=order,
                   log=log, boxes=boxes)
    mp_ = out.with_name(out.name + ".manifest.csv")
    if not mp_.exists():
        tmp = mp_.with_name(mp_.name + ".tmp")
        man.to_csv(tmp, index=False)
        os.replace(tmp, mp_)
    return out


def check_against_crops(results_dir, crop_dir, order: str, tar: str, points, scratch, workers="auto",
                        cth_variable: str = "cth", log=None, cidx: pd.DataFrame | None = None, **extract_kw) -> dict:
    """Run the parallax correction again from the crops of one processed CPP TAR (and the CTX crops of the same
    times) and compare every value with the stored result of each scene. ``equal`` is True when every processed
    scene of the TAR gives a part identical to the original part."""
    import numpy as np
    from .api import extract
    from .crops import CropCTH
    from .extraction.run import load_part
    results = Path(results_dir)
    idx = crop_index(crop_dir) if cidx is None else cidx
    mine = idx[(idx.source_order == order) & (idx.source_tar == tar)]
    if mine.empty:
        return dict(order=order, tar=tar, equal=False, n_scenes=0, n_equal=0, note="no crop")
    orig = results / CONFIG / "parts" / "points"
    done = [s for s in mine.scene if (orig / s).exists()]
    if not done:
        return dict(order=order, tar=tar, equal=False, n_scenes=0, n_equal=0, note="no processed scene")
    times = set(mine[mine.scene.isin(done)].nominal_time)
    ctx = idx[idx["product"].astype(str).str.upper().str.startswith("CTX") & idx.nominal_time.isin(times)]
    out = Path(scratch) / f"check_{Path(tar).stem}"
    shutil.rmtree(out, ignore_errors=True)
    try:
        crop_path = mine.crop_path.iloc[0]
        paths = [str(Path(crop_path) / s) for s in done]
        extract(paths, out, points=points, parallax="cth",
                cth_source=CropCTH(sorted(set(ctx.crop_path)), variable=cth_variable), workers=workers,
                log=log or (lambda *a: None), assemble=False, resume=False, **extract_kw)
        n_eq, diff = 0, []
        for s in done:
            p = out / "parts" / "points" / s
            if not p.exists():
                diff.append(f"{s}: no part from crops")
                continue
            with load_part(orig / s) as a, load_part(p) as b:
                bad = [v for v in a.data_vars if v not in b or not np.array_equal(
                    a[v].values, b[v].values, equal_nan=a[v].dtype.kind == "f")]
                if list(a.site_id.values) != list(b.site_id.values):
                    bad.append("site_id")
            if bad:
                diff.append(f"{s}: {bad[:4]}")
            else:
                n_eq += 1
        return dict(order=order, tar=tar, equal=not diff and n_eq == len(done), n_scenes=len(done), n_equal=n_eq,
                    note="; ".join(diff[:3]))
    finally:
        shutil.rmtree(out, ignore_errors=True)


CROP_RUN_COLS = ["utc", "crop_path", "n_scenes", "n_failed", "seconds", "note"]


def process_crops(cpp_crop_dir, ctx_crop_dir, results_dir, points, skip_results=(), workers="auto",
                  cth_variable: str = "cth", log=print, **extract_kw) -> dict:
    """Parallax-correct CPP scenes that exist only as crops (e.g. CPP held on Google Drive, cropped without a raw copy
    on this machine), using the CTX crops of the same nominal times.

    ``cpp_crop_dir``: crop files whose CPP scenes are processed; ``ctx_crop_dir``: crop files searched for CTX scenes
    (CPP files there are ignored). Parts go to ``results_dir/parallax_cth/parts`` (keep it apart from the folder of
    :func:`run`: both write their own part manifest); :func:`assemble` and :func:`table` work on it unchanged.
    A scene is skipped when its part exists in ``results_dir`` or in one of ``skip_results`` (other results folders,
    e.g. the one of :func:`run`), so a scene corrected from a raw TAR is never corrected twice. The same scene in two
    crop files is processed once. Scenes without a CTX crop yet wait; re-running picks them up once it exists.
    Every crop file processed is logged in ``results_dir/crop_parallax_runs.csv``. Same results as from the raw files
    (see :func:`check_against_crops`).
    """
    from .api import extract
    from .crops import CropCTH
    results = Path(results_dir)
    cidx = crop_index(cpp_crop_dir)
    cpp = cidx[cidx["product"].astype(str).str.upper().str.startswith("CPP")].drop_duplicates("scene")
    tidx = crop_index(ctx_crop_dir)
    ctx = tidx[tidx["product"].astype(str).str.upper().str.startswith("CTX")].drop_duplicates("nominal_time")
    done = set()
    for r in [results, *[Path(p) for p in skip_results]]:
        d = r / CONFIG / "parts" / "points"
        if d.is_dir():
            done |= set(os.listdir(d))
    todo = cpp[~cpp.scene.isin(done)]
    have = todo.nominal_time.isin(set(ctx.nominal_time))
    ready, wait = todo[have], todo[~have]
    out = dict(cpp_scenes=len(cpp), done_before=len(cpp) - len(todo), waiting_ctx=len(wait), processed=0, failed=0,
               crop_files=0)
    runs = results / "crop_parallax_runs.csv"
    for crop_path, g in ready.groupby("crop_path"):
        t0 = time.time()
        paths = [str(Path(crop_path) / s) for s in sorted(g.scene)]
        cfiles = sorted(set(ctx.loc[ctx.nominal_time.isin(set(g.nominal_time)), "crop_path"]))
        note = ""
        try:
            s = extract(paths, results / CONFIG, points=points, parallax="cth",
                        cth_source=CropCTH(cfiles, variable=cth_variable,
                                           reference=extract_kw.get("cth_reference", "sea_level")),
                        workers=workers, log=lambda *a: None, assemble=False, **extract_kw)
            nf = len(s.get("failed", []))
            if nf:
                note = f"failed {s['failed'][:2]}"[:300]
        except Exception as e:  # noqa: BLE001
            nf, note = len(paths), f"{type(e).__name__}: {e}"[:300]
        sec = round(time.time() - t0)
        out["processed"] += len(paths) - nf
        out["failed"] += nf
        out["crop_files"] += 1
        row = dict(utc=_now(), crop_path=crop_path, n_scenes=len(paths) - nf, n_failed=nf, seconds=sec, note=note)
        pd.DataFrame([row], columns=CROP_RUN_COLS).to_csv(runs, mode="a", header=not runs.exists(), index=False)
        if log:
            log(f"{Path(crop_path).name}: {len(paths) - nf} scenes corrected from crops, {nf} failed, {sec} s")
    return out


def raw_deletion_plan(raw_dir, results_dir, order_table, crop_dir, checks: pd.DataFrame | None = None,
                      boxes=None) -> pd.DataFrame:
    """Which local raw TARs may be removed, with the reason. Rules:

    * every TAR: a crop file exists, it holds every scene of the TAR, and its windows still match the digests taken
      from the original files; with ``boxes``, every scene in a CML network period also holds that network's box;
    * CPP TAR: processed, and the correction from its crops equalled the stored result (``checks``); no scene of it
      still waits for CTX from an incomplete CTX order;
    * CTX TAR: every CPP TAR with scenes at its times is processed and passed the check, and every CM SAF CPP order
      covering its days is complete.
    """
    from .crops import missing_boxes, verify_crop_file
    raw, results = Path(raw_dir), Path(results_dir)
    idx = scene_index(raw, order_table)
    cidx = crop_index(crop_dir)
    done = _processed(results)
    ok_check = set() if checks is None or checks.empty else set(checks.loc[checks.equal.astype(str) == "True", "tar"])
    miss = _missing_open(results)
    ctx_orders = order_table[order_table["product"] == "CTX"]
    cpp_orders = order_table[(order_table["product"] == "CPP") & order_table.order_id.map(is_server_order)]
    complete = {o: _order_complete(raw, o) for o in order_table.order_id}
    cpp = idx[idx["product"] == "CPP"]
    verified = {}
    rows = []
    for (order, tar), g in idx.groupby(["order", "tar"]):
        prod = g["product"].iloc[0]
        size = (raw / order / tar).stat().st_size
        c = cidx[(cidx.source_order == order) & (cidx.source_tar == tar)]
        why = ""
        if c.empty:
            why = "not cropped"
        elif not set(g.basename) <= set(c.scene):
            why = f"crop holds {c.scene.nunique()} of {g.basename.nunique()} scenes"
        else:
            cp = c.crop_path.iloc[0]
            if cp not in verified:
                verified[cp] = not verify_crop_file(cp)
            if not verified[cp]:
                why = "crop check failed"
            elif boxes:
                mb = missing_boxes(cp, boxes)
                if len(mb):
                    why = "crop lacks CML box " + ",".join(sorted(set(mb.box_id)))
        if not why and prod == "CPP":
            if tar not in done:
                why = "not processed yet"
            elif tar not in ok_check:
                why = "correction from crops not checked (or not equal)"
            else:
                m = miss[(miss.order == order) & (miss.tar == tar)] if len(miss) else miss
                days = set(pd.to_datetime(m.nominal_time).dt.normalize()) if len(m) else set()
                for d in days:
                    cov = ctx_orders[(ctx_orders.begin <= d) & (ctx_orders.end >= d)]
                    if len(cov) and not all(complete[o] for o in cov.order_id):
                        why = "scenes still wait for CTX"
                        break
        elif not why:
            partners = cpp[cpp.nominal_time.isin(set(g.nominal_time))]
            pend = [x for x in partners.tar.unique() if x not in done or x not in ok_check]
            days = set(g.nominal_time.dt.normalize())
            cov = {o for d in days for o in cpp_orders[(cpp_orders.begin <= d) & (cpp_orders.end >= d)].order_id}
            if pend:
                why = f"{len(pend)} CPP TARs of these times not processed/checked"
            elif not all(complete[o] for o in cov):
                why = "CPP order of these days not complete"
        rows.append(dict(order=order, tar=tar, product=prod, size_bytes=size, n_scenes=g.basename.nunique(),
                         crop_file=c.crop_path.iloc[0] if len(c) else "", deletable=why == "", reason=why or "ok"))
    return pd.DataFrame(rows, columns=["order", "tar", "product", "size_bytes", "n_scenes", "crop_file", "deletable",
                                       "reason"])


def retire_tars(raw_dir, plan: pd.DataFrame, log=print) -> int:
    """Remove the raw TARs marked ``deletable`` in ``plan`` (from :func:`raw_deletion_plan`), checking each crop
    again first. Each one is written to ``<order>/retired.csv`` before the file is removed, so downloads and
    order completeness treat it as present. Returns the number removed. The member list cache stays."""
    from .crops import verify_crop_file
    n = 0
    for r in plan[plan.deletable.astype(str) == "True"].itertuples():
        p = Path(raw_dir) / r.order / r.tar
        if not p.exists():
            continue
        if not r.crop_file or not Path(r.crop_file).exists() or verify_crop_file(r.crop_file):
            if log:
                log(f"kept {r.order}/{r.tar}: crop missing or failed its check")
            continue
        rp = Path(raw_dir) / r.order / RETIRED
        row = pd.DataFrame([dict(tar=r.tar, size_bytes=int(p.stat().st_size), utc=_now(), crop_file=r.crop_file,
                                 reason="cropped and checked")])
        with _LOCK:
            row.to_csv(rp, mode="a", header=not rp.exists(), index=False)
        p.unlink()
        n += 1
    if log:
        log(f"removed {n} raw TARs (cropped and checked)")
    return n
