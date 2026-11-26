"""Retrieval: selected members over HTTP ranges (default) or whole TARs (fallback), resumable and verified.

Every retrieved file is recorded in a persistent manifest (``manifest.csv`` in the destination). A file is only
renamed from ``*.part`` to its final name after it passed :func:`integrity.verify_member_file` (members) or the
TAR checks (archives). Nothing is ever deleted unless it is a ``*.part`` file of this package that failed verification.
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd

from .integrity import md5_file, verify_member_file
from .sources import http_source, local_source, url_without_userinfo
from .tar_index import TarMember, verify_member_header, walk_tar

MANIFEST_COLS = ["file", "kind", "tar", "member", "data_offset", "size_bytes", "sha256", "md5", "md5_official",
                 "method", "status", "n_chunks_verified", "retrieved_utc", "seconds", "source_url"]
_LOCK = threading.Lock()


class TransferTooLarge(RuntimeError):
    """Planned transfer exceeds the configured limit; re-run with an explicit confirmation."""


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def read_manifest(dest: Path) -> pd.DataFrame:
    p = Path(dest) / "manifest.csv"
    if p.exists():
        return pd.read_csv(p, dtype=str)
    return pd.DataFrame(columns=MANIFEST_COLS)


def append_manifest(dest: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p = Path(dest) / "manifest.csv"
    with _LOCK:
        df = pd.DataFrame(rows).reindex(columns=MANIFEST_COLS)
        df.to_csv(p, mode="a", header=not p.exists(), index=False)


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def _get_range_to_file(session, url, lo, hi, fh, retries=8, chunk=1 << 20):
    """Stream [lo, hi] into the open file at its current position; resumes inside the range on failure."""
    pos = lo
    for k in range(retries):
        try:
            r = session.get(url, headers={"Range": f"bytes={pos}-{hi}"}, timeout=300, stream=True)
            if r.status_code != 206:
                r.close()
                raise IOError(f"HTTP {r.status_code}")
            for b in r.iter_content(chunk):
                fh.write(b)
                pos += len(b)
            r.close()
            if pos == hi + 1:
                return
            raise IOError(f"short body: got to {pos}, wanted {hi + 1}")
        except OSError:
            if k == retries - 1:
                raise
            time.sleep(min(60, 2 ** k))
    raise IOError("unreachable")


def fetch_member(session, tar_url: str, m: TarMember, dest: Path, tar_name: str) -> dict:
    """Retrieve one member over a byte range into ``dest/<basename>`` (resumable ``.part``), then verify it."""
    final = dest / m.basename
    part = dest / (m.basename + ".part")
    t0 = time.time()
    src = http_source(tar_url, session, block=512)
    verify_member_header(src, m)
    have = part.stat().st_size if part.exists() else 0
    if have > m.size:
        part.unlink()
        have = 0
    with open(part, "ab") as fh:
        if have < m.size:
            _get_range_to_file(session, tar_url, m.data_offset + have, m.data_offset + m.size - 1, fh)
    try:
        rep = verify_member_file(part, m.size)
    except Exception:
        part.unlink(missing_ok=True)  # our own unverified partial file
        raise
    os.replace(part, final)
    return dict(file=final.name, kind="member", tar=tar_name, member=m.name, data_offset=m.data_offset,
                size_bytes=m.size, sha256=rep["sha256"], method="http_range", status="ok",
                n_chunks_verified=rep["n_chunks"], retrieved_utc=_now(), seconds=round(time.time() - t0, 1),
                source_url=url_without_userinfo(tar_url))


def fetch_members(order_url: str, members: pd.DataFrame, dest: Path, session, workers: int = 8,
                  progress=None) -> pd.DataFrame:
    """Retrieve the listed members (rows of the member inventory) that are not yet verified in the manifest."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    man = read_manifest(dest)
    done = set(man.loc[man.status == "ok", "file"]) if len(man) else set()
    todo = [r for r in members.itertuples() if Path(r.member).name not in done or not (dest / Path(r.member).name).exists()]
    out = []

    def one(r):
        m = TarMember(r.member, int(r.header_offset), int(r.data_offset), int(r.size_bytes), int(r.mtime), "0")
        rec = fetch_member(session, urljoin(order_url, r.tar), m, dest, r.tar)
        append_manifest(dest, [rec])
        return rec
    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for i, f in enumerate(as_completed(futs)):
            r = futs[f]
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                rec = dict(file=Path(r.member).name, kind="member", tar=r.tar, member=r.member, status=f"FAILED: {e}",
                           retrieved_utc=_now(), method="http_range")
                append_manifest(dest, [rec])
                out.append(rec)
            if progress:
                progress(i + 1, len(todo))
    return pd.DataFrame(out, columns=MANIFEST_COLS)


def download_tar(session, tar_url: str, dest: Path, workers: int = 8, segment: int = 64 << 20,
                 md5_official: str | None = None, verify_members: bool = True) -> dict:
    """Whole-TAR download in parallel, resumable byte-range segments, then MD5 and structural verification.

    Falls back to a single streamed GET when the server does not support ranges.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = tar_url.rstrip("/").rsplit("/", 1)[-1]
    final, part = dest / name, dest / (name + ".part")
    journal = dest / (name + ".segments")
    t0 = time.time()
    if not final.exists():
        r = session.get(tar_url, headers={"Range": "bytes=0-0"}, timeout=120, stream=True)
        ranged = r.status_code == 206
        size = int(r.headers["Content-Range"].split("/")[-1]) if ranged else int(r.headers.get("Content-Length", -1))
        r.close()
        if free_bytes(dest) < size + (1 << 30):
            raise OSError(f"not enough free disk space for {name} ({size / 2**30:.2f} GiB)")
        if not ranged:
            with session.get(tar_url, stream=True, timeout=600) as g, open(part, "wb") as fh:
                for b in g.iter_content(1 << 20):
                    fh.write(b)
        else:
            done = set(int(x) for x in journal.read_text().split()) if journal.exists() and part.exists() else set()
            if not part.exists() or part.stat().st_size != size:
                with open(part, "wb") as fh:
                    fh.truncate(size)
                done = set()
            todo = [i for i in range((size + segment - 1) // segment) if i not in done]
            tl = threading.local()

            def seg(i):
                lo, hi = i * segment, min(size, (i + 1) * segment) - 1
                with open(part, "r+b") as fh:
                    fh.seek(lo)
                    _get_range_to_file(session, tar_url, lo, hi, fh)
                with _LOCK:
                    with open(journal, "a") as j:
                        j.write(f"{i}\n")
                return i
            _ = tl
            with ThreadPoolExecutor(max(1, workers)) as ex:
                list(ex.map(seg, todo))
        if part.stat().st_size != size:
            raise IOError(f"{name}: size {part.stat().st_size} != server size {size}")
        os.replace(part, final)
        journal.unlink(missing_ok=True)
    md5 = md5_file(final)
    members = list(walk_tar(local_source(final)))  # verifies every header checksum and the end-of-archive marker
    status = "ok"
    if md5_official:
        status = "ok" if md5_official.lower() == md5 else "MD5_MISMATCH"
    nck = 0
    if verify_members and status == "ok":
        from .integrity import verify_hdf5_chunks
        src = local_source(final)
        for m in members:
            if m.name.endswith(".nc"):
                nck += verify_hdf5_chunks(src.window(m.data_offset, m.size))["n_chunks"]
    rec = dict(file=name, kind="tar", tar=name, size_bytes=final.stat().st_size, md5=md5,
               md5_official=md5_official or "", method="http_segmented", status=status, n_chunks_verified=nck,
               retrieved_utc=_now(), seconds=round(time.time() - t0, 1), source_url=url_without_userinfo(tar_url))
    append_manifest(dest, [rec])
    rec["members"] = members
    return rec


def extract_members_from_tar(tar_path: Path, dest: Path, names: list[str] | None = None) -> list[Path]:
    """Copy members out of a local, verified TAR by their header offsets (no path from the archive is trusted:
    only the base name is used), then verify each file. Returns the written paths."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    src = local_source(tar_path)
    for m in walk_tar(src):
        if names is not None and m.name not in names and m.basename not in names:
            continue
        if not m.basename.endswith(".nc") or "/" in m.basename or m.basename.startswith("."):
            continue
        p = dest / m.basename
        part = dest / (m.basename + ".part")
        with open(tar_path, "rb") as f, open(part, "wb") as g:
            f.seek(m.data_offset)
            remaining = m.size
            while remaining:
                b = f.read(min(remaining, 8 << 20))
                g.write(b)
                remaining -= len(b)
        verify_member_file(part, m.size)
        os.replace(part, p)
        out.append(p)
    return out


def tarfile_member_bytes(tar_path: Path, member: str) -> bytes:
    """Conventional extraction through the standard library (used only by validation to compare bytes)."""
    with tarfile.open(tar_path, "r:") as t:
        f = t.extractfile(member)
        return f.read()
