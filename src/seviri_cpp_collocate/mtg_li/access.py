"""EUMETSAT Data Store access for MTG LI L2 products (via ``eumdac``), with MD5-verified, resumable downloads.

Credentials (EUMETSAT API consumer key + secret) are taken, in this order, from: explicit arguments (e.g. a
``getpass`` prompt), the environment (``EUMETSAT_CONSUMER_KEY`` / ``EUMETSAT_CONSUMER_SECRET``), or the user's own
``~/.eumdac/credentials`` file (``key,secret``). They are never printed, logged or written by this module.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

COLLECTIONS = {
    "LFL": "EO:EUM:DAT:0691",  # Lightning Flashes          (recommended for site/DSD studies)
    "LGR": "EO:EUM:DAT:0782",  # Lightning Groups
    "LEF": "EO:EUM:DAT:0690",  # Lightning Events Filtered
    "AF": "EO:EUM:DAT:0686",   # Accumulated Flashes        (30-s, 2-km FCI grid)
    "AFA": "EO:EUM:DAT:0687",  # Accumulated Flash Area
    "AFR": "EO:EUM:DAT:0688",  # Accumulated Flash Radiance
}
LI_START = "2024-07-04"  # first day of the LI L2 archive (collection metadata)


def credentials(key: str | None = None, secret: str | None = None) -> tuple[str, str]:
    if key and secret:
        return key, secret
    k, s = os.environ.get("EUMETSAT_CONSUMER_KEY"), os.environ.get("EUMETSAT_CONSUMER_SECRET")
    if k and s:
        return k, s
    f = Path.home() / ".eumdac" / "credentials"
    if f.exists():
        parts = f.read_text().strip().split(",")
        if len(parts) == 2 and all(parts):
            return parts[0], parts[1]
    raise PermissionError("no EUMETSAT API credentials: pass key/secret (e.g. getpass), set EUMETSAT_CONSUMER_KEY/"
                          "EUMETSAT_CONSUMER_SECRET, or create ~/.eumdac/credentials ('key,secret', chmod 600). "
                          "Keys: https://api.eumetsat.int/api-key/")


def token(key: str | None = None, secret: str | None = None):
    import eumdac

    return eumdac.AccessToken(credentials(key, secret))


def _retry(fn, tries=8, base=4):   # waits 4, 8, ... 300 s: rides out a ~10-min DNS/network/Data Store outage
    for k in range(tries):
        try:
            return fn()
        except Exception:  # noqa: BLE001  (network / 5xx / token refresh)
            if k == tries - 1:
                raise
            time.sleep(min(300, base * 2 ** k))


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def search(tok, start, end, product: str = "LFL") -> pd.DataFrame:
    """Products of ``product`` whose sensing interval intersects [start, end) (UTC)."""
    import eumdac

    col = eumdac.DataStore(tok).get_collection(COLLECTIONS[product])
    s, e = _utc(start), _utc(end)
    res = _retry(lambda: list(col.search(dtstart=s.to_pydatetime(), dtend=e.to_pydatetime())))
    rows = [dict(product_id=str(p), start=_utc(p.sensing_start), end=_utc(p.sensing_end), size_kb=p.size,
                 md5=getattr(p, "md5", None)) for p in res]
    df = pd.DataFrame(rows, columns=["product_id", "start", "end", "size_kb", "md5"])
    return df[(df.end > s) & (df.start < e)].drop_duplicates("product_id").sort_values("start").reset_index(drop=True)


def local_name(product: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Short, Windows-safe file name for the BODY netCDF of one product."""
    return f"{product}_{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.nc"


def parse_local_name(path) -> tuple[pd.Timestamp, pd.Timestamp]:
    _, a, b = Path(path).stem.split("_")
    return pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")


def fetch_product(tok, row, dest: Path, product: str = "LFL") -> Path:
    """Download one product zip (in memory), verify its MD5, keep only the BODY netCDF as ``dest/<short name>``."""
    import eumdac

    dest = Path(dest)
    out = dest / f"{row.start:%Y}" / f"{row.start:%m%d}" / local_name(product, row.start, row.end)
    if out.exists() and out.stat().st_size > 0:
        return out

    def _get():
        p = eumdac.DataStore(tok).get_product(COLLECTIONS[product], row.product_id)
        with p.open() as f:
            return f.read()
    blob = _retry(_get)
    if row.md5 and hashlib.md5(blob).hexdigest() != str(row.md5).lower():
        blob = _retry(_get)  # one re-download, then fail loudly
        if hashlib.md5(blob).hexdigest() != str(row.md5).lower():
            raise IOError(f"MD5 mismatch for {row.product_id}")
    z = zipfile.ZipFile(io.BytesIO(blob))
    body = [n for n in z.namelist() if "BODY" in n and n.endswith(".nc")]
    if len(body) != 1:
        raise IOError(f"{row.product_id}: expected one BODY netCDF, found {body}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(z.read(body[0]))
    os.replace(tmp, out)
    return out


def download_days(tok, days, dest, product: str = "LFL", workers: int = 8, log=print) -> list[Path]:
    """All products intersecting the given UTC days (a 10-min product can straddle midnight). Resumable."""
    days = sorted({pd.Timestamp(d).normalize() for d in days})
    files = []
    for d in days:
        prods = search(tok, d, d + pd.Timedelta(days=1), product)
        with ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(lambda r: fetch_product(tok, r, Path(dest), product), prods.itertuples()))
        files += got
        log(f"{dt.datetime.utcnow():%H:%M:%S} LI {product} {d:%Y-%m-%d}: {len(got)} products")
    return sorted(set(files))
