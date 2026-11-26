"""CM SAF order directory: TAR listing, range-support detection and the member (scene) inventory."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd

from .auth import make_session
from .sources import http_source, local_source, probe_size, url_without_userinfo
from .tar_index import parse_scene_name, walk_tar

DEFAULT_BASE = "https://cmsaf.dwd.de/data/"


def order_url(order_id: str, base: str = DEFAULT_BASE) -> str:
    if order_id.startswith("http"):
        return order_id if order_id.endswith("/") else order_id + "/"
    if not re.fullmatch(r"ORD\d+", order_id):
        raise ValueError(f"order id must look like 'ORD73004', got {order_id!r}")
    return urljoin(base, order_id + "/")


def list_order(order_id: str, session=None, base: str = DEFAULT_BASE) -> pd.DataFrame:
    """List the TAR files of an order with size, ETag, Last-Modified and HTTP range support (verified per file)."""
    s = session or make_session()
    url = order_url(order_id, base)
    for k in range(5):
        try:
            r = s.get(url, timeout=60)
            break
        except OSError:
            if k == 4:
                raise
            time.sleep(2 ** (k + 1))
    if r.status_code != 200:
        raise PermissionError(f"order directory {url_without_userinfo(url)} answered HTTP {r.status_code} "
                              "(expired order, wrong id or missing credentials)")
    names = sorted(set(re.findall(r'href="([^"?/]+\.tar)"', r.text)))
    others = sorted(set(re.findall(r'href="([^"?/]+)"', r.text)) - set(names))

    def one(n):
        u = urljoin(url, n)
        size, rng = probe_size(u, s)
        for k in range(5):
            try:
                h = s.head(u, timeout=60)
                break
            except OSError:
                if k == 4:
                    raise
                time.sleep(2 ** (k + 1))
        return dict(tar=n, url=url_without_userinfo(u), size_bytes=size, range_supported=rng,
                    etag=h.headers.get("ETag", ""), last_modified=h.headers.get("Last-Modified", ""),
                    checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(one, names))
    df = pd.DataFrame(rows)
    df.attrs["other_files"] = others
    df.attrs["order_url"] = url_without_userinfo(url)
    return df


def member_inventory(order_id: str, tars: pd.DataFrame | None = None, session=None, tar_dir: str | Path | None = None,
                     base: str = DEFAULT_BASE, workers: int = 8) -> pd.DataFrame:
    """Walk every TAR's headers (HTTP ranges, or local TARs in ``tar_dir``) and map members to scenes."""
    s = None if tar_dir else (session or make_session())
    if tar_dir:
        names = sorted(p.name for p in Path(tar_dir).glob("*.tar"))
    else:
        names = list((tars if tars is not None else list_order(order_id, s, base)).tar)
    url = order_url(order_id, base)

    def one(n):
        src = local_source(Path(tar_dir) / n) if tar_dir else http_source(urljoin(url, n), s, block=512)
        out = []
        for m in walk_tar(src):
            p = parse_scene_name(m.name) or {}
            out.append(dict(tar=n, member=m.name, header_offset=m.header_offset, data_offset=m.data_offset,
                            size_bytes=m.size, mtime=m.mtime, product=p.get("product"),
                            nominal_time=p.get("nominal_time"), version_code=p.get("version"), source=p.get("source")))
        return out
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(one, names) for r in part]
    df = pd.DataFrame(rows)
    if len(df):
        df["nominal_time"] = pd.to_datetime(df["nominal_time"])
        df = df.sort_values(["nominal_time", "tar"]).reset_index(drop=True)
    return df


def save_inventory(dest: Path, order_id: str, tars: pd.DataFrame, members: pd.DataFrame) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    tars.to_csv(dest / f"{order_id}_tars.csv", index=False)
    members.to_csv(dest / f"{order_id}_members.csv", index=False)
    summary = dict(order_id=order_id, order_url=tars.attrs.get("order_url", ""), n_tars=int(len(tars)),
                   total_bytes=int(tars.size_bytes.sum()), range_supported_all=bool(tars.range_supported.all()),
                   other_files=tars.attrs.get("other_files", []), n_members=int(len(members)),
                   n_scenes=int(members.nominal_time.nunique()) if len(members) else 0,
                   first_scene=str(members.nominal_time.min()) if len(members) else None,
                   last_scene=str(members.nominal_time.max()) if len(members) else None,
                   products=sorted(members["product"].dropna().unique().tolist()) if len(members) else [],
                   duplicate_scene_names=int(members.member.duplicated().sum()) if len(members) else 0)
    if len(members):
        t = members.nominal_time.dropna().sort_values().drop_duplicates()
        gaps = t.diff().dropna()
        summary["cadence_minutes_mode"] = float(gaps.mode().iloc[0].total_seconds() / 60) if len(gaps) else None
        summary["missing_slots"] = int(sum(int(g.total_seconds() // 900) - 1 for g in gaps if g.total_seconds() > 900))
    (dest / f"{order_id}_inventory.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def load_inventory(dest: Path, order_id: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    t, m = dest / f"{order_id}_tars.csv", dest / f"{order_id}_members.csv"
    if t.exists() and m.exists():
        return pd.read_csv(t), pd.read_csv(m, parse_dates=["nominal_time"])
    return None
