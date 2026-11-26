"""Seekable read-only byte sources: local files, HTTP byte ranges, and windows (TAR members) inside either.

h5py can open any of these as a file-like object, so the same scene reader works on a local NetCDF file, on a
member inside a local TAR, and on a member inside a remote TAR read through HTTP range requests.
"""
from __future__ import annotations

import io
import os
import threading
import time
from typing import Callable

Fetch = Callable[[int, int], bytes]  # inclusive byte range [lo, hi]


class ByteSource(io.RawIOBase):
    """Seekable, read-only file-like object over a ``fetch(lo, hi)`` callable, with a block cache.

    ``bytes_read`` and ``requests`` count what was actually transferred, which the benchmarks report.
    """

    def __init__(self, fetch: Fetch, size: int, block: int = 256 * 1024, name: str = ""):
        super().__init__()
        self._fetch, self._size, self._block = fetch, int(size), int(block)
        self._pos = 0
        self._cache: dict[int, bytes] = {}
        self.bytes_read = 0
        self.requests = 0
        self.name = name

    # io.RawIOBase protocol -------------------------------------------------------------------------------------
    def readable(self) -> bool:  # noqa: D102
        return True

    def seekable(self) -> bool:  # noqa: D102
        return True

    def tell(self) -> int:  # noqa: D102
        return self._pos

    @property
    def size(self) -> int:
        return self._size

    def seek(self, off: int, whence: int = 0) -> int:  # noqa: D102
        if whence == 0:
            self._pos = off
        elif whence == 1:
            self._pos += off
        else:
            self._pos = self._size + off
        return self._pos

    def _blk(self, k: int) -> bytes:
        b = self._cache.get(k)
        if b is None:
            lo = k * self._block
            hi = min(self._size, lo + self._block) - 1
            b = self._fetch(lo, hi)
            if len(b) != hi - lo + 1:
                raise IOError(f"short read {len(b)} != {hi - lo + 1} at {lo}")
            self._cache[k] = b
            self.bytes_read += len(b)
            self.requests += 1
        return b

    def readinto(self, b) -> int:  # noqa: D102
        n = min(len(b), self._size - self._pos)
        if n <= 0:
            return 0
        out, pos, got = memoryview(b), self._pos, 0
        while got < n:
            k = pos // self._block
            blk = self._blk(k)
            o = pos - k * self._block
            m = min(n - got, len(blk) - o)
            out[got:got + m] = blk[o:o + m]
            got += m
            pos += m
        self._pos = pos
        return n

    def read_range(self, lo: int, hi: int) -> bytes:
        """Exact, uncached inclusive range [lo, hi] (used for TAR headers and whole members)."""
        d = self._fetch(lo, hi)
        if len(d) != hi - lo + 1:
            raise IOError(f"short read {len(d)} != {hi - lo + 1} at {lo}")
        self.bytes_read += len(d)
        self.requests += 1
        return d

    def window(self, offset: int, size: int, block: int | None = None, name: str = "") -> "ByteSource":
        """Read-only view of [offset, offset + size) of this source (e.g. one TAR member)."""
        if offset < 0 or offset + size > self._size:
            raise ValueError("window outside source")
        parent = self

        def fetch(lo, hi):
            return parent._fetch(offset + lo, offset + hi)
        return ByteSource(fetch, size, block or self._block, name=name)


def local_source(path: str | os.PathLike, block: int = 1024 * 1024) -> ByteSource:
    """Byte source over a local file (thread-safe)."""
    f = open(path, "rb")  # noqa: SIM115 - lifetime is the source's lifetime
    lock = threading.Lock()
    f.seek(0, 2)
    size = f.tell()

    def fetch(lo, hi):
        with lock:
            f.seek(lo)
            return f.read(hi - lo + 1)
    src = ByteSource(fetch, size, block, name=str(path))
    src._file = f  # keep a reference so it is closed with the source
    return src


class RangeNotSupported(IOError):
    """The server answered a byte-range request with something other than HTTP 206."""


def http_source(url: str, session, size: int | None = None, retries: int = 6, timeout: float = 120,
                block: int = 256 * 1024) -> ByteSource:
    """Byte source over an HTTP(S) URL using ``Range`` requests (requires HTTP 206 support).

    Retries with exponential backoff on 429/5xx and connection errors. A 200 answer to a range request (server
    ignoring ``Range``) raises :class:`RangeNotSupported` instead of silently downloading the whole file.
    """
    def fetch(lo, hi):
        last = None
        for k in range(retries):
            try:
                r = session.get(url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=timeout, stream=True)
                try:
                    if r.status_code == 206:
                        data = r.content
                        if len(data) == hi - lo + 1:
                            return data
                        last = IOError(f"short 206 body {len(data)} for {lo}-{hi}")
                    elif r.status_code == 200:
                        raise RangeNotSupported(f"server ignored Range header (HTTP 200) for {lo}-{hi}")
                    elif r.status_code in (408, 429, 500, 502, 503, 504):
                        last = IOError(f"HTTP {r.status_code}")
                    else:
                        raise IOError(f"HTTP {r.status_code} for range {lo}-{hi}")
                finally:
                    r.close()
            except RangeNotSupported:
                raise
            except OSError as e:  # requests' ConnectionError/Timeout derive from OSError (IOError)
                last = e
                if "HTTP 4" in str(e) and "HTTP 408" not in str(e) and "HTTP 429" not in str(e):
                    raise
            time.sleep(min(60.0, 2.0 ** k))
        raise IOError(f"range {lo}-{hi} failed after {retries} attempts: {last}")

    if size is None:
        size = probe_size(url, session, timeout=timeout)[0]
    return ByteSource(fetch, size, block, name=url_without_userinfo(url))


def probe_size(url: str, session, timeout: float = 60, retries: int = 5) -> tuple[int, bool]:
    """(size in bytes, range_supported) from a one-byte range request (retried on connection errors)."""
    for k in range(retries):
        try:
            return _probe_once(url, session, timeout)
        except OSError:
            if k == retries - 1:
                raise
            time.sleep(min(60.0, 2.0 ** (k + 1)))
    raise IOError("unreachable")


def _probe_once(url, session, timeout):
    r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout, stream=True)
    try:
        if r.status_code == 206 and "Content-Range" in r.headers:
            return int(r.headers["Content-Range"].split("/")[-1]), True
        if r.status_code == 200:
            return int(r.headers.get("Content-Length", -1)), False
        raise IOError(f"HTTP {r.status_code} for {url_without_userinfo(url)}")
    finally:
        r.close()


def url_without_userinfo(url: str) -> str:
    """Strip any ``user:password@`` and query string so URLs can be logged and stored safely."""
    from urllib.parse import urlsplit, urlunsplit
    s = urlsplit(url)
    host = s.hostname or ""
    if s.port:
        host += f":{s.port}"
    return urlunsplit((s.scheme, host, s.path, "", ""))
