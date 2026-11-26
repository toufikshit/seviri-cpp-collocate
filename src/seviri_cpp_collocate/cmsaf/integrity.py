"""Integrity checks for downloaded TARs and selectively retrieved members.

Whole TAR
    * MD5 over the full archive (compared with an official checksum when one is supplied - CM SAF order directories
      checked so far publish none, so the computed value is recorded for later comparison);
    * size equals the server's Content-Length / Content-Range total;
    * every TAR header checksum and the end-of-archive marker (see :mod:`tar_index`).

Selectively retrieved member (justification: no per-member checksum is published)
    * exact byte length from the verified TAR header;
    * the member's own header re-read and checksum-verified;
    * HDF5 superblock signature;
    * every chunk of every chunked variable is inflated: deflate streams carry an Adler-32 checksum which zlib
      verifies, and the inflated length must equal the chunk shape x item size. A transfer error anywhere in the
      compressed data therefore fails the check;
    * a SHA-256 of the member bytes is recorded for reproducibility;
    * equality of range-retrieved bytes with conventional extraction from a whole, MD5-recorded TAR is tested once per
      order by the integration validation (``validate``).
"""
from __future__ import annotations

import hashlib
import threading
import zlib
from pathlib import Path

import numpy as np

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def md5_file(path: str | Path, block: int = 8 << 20) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity, not security
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path: str | Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def read_md5_list(path: str | Path) -> dict[str, str]:
    """Parse ``<md5>  <file name>`` lines (md5sum format)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 2 and len(p[0]) == 32:
            out[Path(p[-1].lstrip("*")).name] = p[0].lower()
    return out


# h5py must not be driven from several threads at once when files are Python file-like objects (TAR windows): that
# fails with "no VOL object wrap context". Downloads stay parallel; only the HDF5 verification is serialised.
_H5_LOCK = threading.RLock()


def verify_hdf5_chunks(fileobj_or_path, variables: list[str] | None = None) -> dict:
    """Inflate every stored chunk of the selected (default: all chunked) datasets and check length + Adler-32.

    Returns ``{"n_datasets", "n_chunks", "compressed_bytes"}``; raises ``ValueError`` on any failure.
    Thread-safe (serialised with a process-wide lock).
    """
    with _H5_LOCK:
        return _verify_hdf5_chunks(fileobj_or_path, variables)


def _verify_hdf5_chunks(fileobj_or_path, variables=None) -> dict:
    import h5py

    n_ds = n_ck = nbytes = 0
    with h5py.File(fileobj_or_path, "r") as h:
        names = []
        h.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in names:
            d = h[n]
            if variables is not None and n not in variables:
                continue
            if d.chunks is None:
                np.asarray(d[()])  # contiguous: reading it is the check that the bytes exist
                n_ds += 1
                continue
            filters = d.id.get_create_plist()
            nf = filters.get_nfilters()
            fids = [filters.get_filter(i)[0] for i in range(nf)]
            if any(f not in (h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_SHUFFLE) for f in fids):
                np.asarray(d[()])  # other filters: let HDF5 decode everything
                n_ds += 1
                continue
            item = d.dtype.itemsize
            expect = int(np.prod(d.chunks)) * item
            for i in range(d.id.get_num_chunks()):
                info = d.id.get_chunk_info(i)
                raw = d.id.read_direct_chunk(info.chunk_offset)[1]
                nbytes += len(raw)
                if h5py.h5z.FILTER_DEFLATE in fids and info.filter_mask == 0:
                    dec = zlib.decompressobj()
                    out = dec.decompress(raw) + dec.flush()
                    if not dec.eof:
                        raise ValueError(f"{n}: chunk {info.chunk_offset} deflate stream incomplete (no Adler-32)")
                    if len(out) != expect:
                        raise ValueError(f"{n}: chunk {info.chunk_offset} inflated to {len(out)} != {expect}")
                n_ck += 1
            n_ds += 1
    return dict(n_datasets=n_ds, n_chunks=n_ck, compressed_bytes=nbytes)


def verify_member_file(path: str | Path, expected_size: int | None = None) -> dict:
    """Full check of one retrieved NetCDF4/HDF5 scene file. Raises ``ValueError`` on failure."""
    p = Path(path)
    size = p.stat().st_size
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{p.name}: size {size} != TAR header size {expected_size}")
    with open(p, "rb") as f:
        if f.read(8) != HDF5_SIGNATURE:
            raise ValueError(f"{p.name}: not an HDF5/NetCDF4 file")
    rep = verify_hdf5_chunks(str(p))
    rep.update(size_bytes=size, sha256=sha256_file(p))
    return rep
