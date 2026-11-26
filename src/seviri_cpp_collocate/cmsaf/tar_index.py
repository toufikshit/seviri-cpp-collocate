"""TAR member inventory from 512-byte headers only (works over HTTP ranges without downloading the archive).

Assumptions (all checked, not assumed):

* POSIX ustar / GNU tar; every header's checksum is verified (unsigned and signed sums accepted, as tar does);
* member data starts at ``header_offset + 512`` and occupies ``ceil(size/512)*512`` bytes (512-byte records);
* GNU long names (type ``L``) and pax extended headers (type ``x``/``g``, ``path``/``size`` keys) are honoured;
* base-256 (GNU binary) size fields are decoded;
* the walk stops at the first all-zero block (end-of-archive marker); a truncated archive raises an error.

The walk issues one small range request per member. CM SAF order TARs hold ~60-70 NetCDF members each.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .sources import ByteSource

BLOCK = 512
SCENE_RE = re.compile(r"(?P<product>[A-Z]{3})(?P<res>[a-z]{2})(?P<time>\d{14})(?P<version>\d{3})(?P<source>[A-Z0-9]+)\.nc$")


@dataclass(frozen=True)
class TarMember:
    name: str
    header_offset: int
    data_offset: int
    size: int
    mtime: int
    typeflag: str

    @property
    def basename(self) -> str:
        return self.name.rsplit("/", 1)[-1]


class TarFormatError(ValueError):
    pass


def header_checksum_ok(hdr: bytes) -> bool:
    field = hdr[148:156]
    try:
        stored = int(field.split(b"\0")[0].strip() or b"0", 8)
    except ValueError:
        return False
    blank = hdr[:148] + b" " * 8 + hdr[156:]
    unsigned = sum(blank)
    signed = sum((b - 256) if b > 127 else b for b in blank)
    return stored in (unsigned, signed)


def _num(field: bytes) -> int:
    if field and field[0] & 0x80:  # GNU base-256
        return int.from_bytes(field[1:], "big")
    s = field.split(b"\0")[0].strip()
    return int(s or b"0", 8)


def parse_header(hdr: bytes, pos: int) -> dict:
    if len(hdr) != BLOCK:
        raise TarFormatError(f"short header at {pos}")
    if not header_checksum_ok(hdr):
        raise TarFormatError(f"TAR header checksum mismatch at offset {pos}")
    name = hdr[0:100].split(b"\0")[0].decode("utf-8", "replace")
    if hdr[257:262] == b"ustar":
        prefix = hdr[345:500].split(b"\0")[0].decode("utf-8", "replace")
        if prefix:
            name = f"{prefix}/{name}"
    return dict(name=name, size=_num(hdr[124:136]), mtime=_num(hdr[136:148]),
                typeflag=hdr[156:157].decode("latin-1") or "0")


def walk_tar(src: ByteSource):
    """Yield :class:`TarMember` for regular files, reading only headers (and long-name/pax records)."""
    pos, longname, paxsize = 0, None, None
    size_total = src.size
    zero = b"\0" * BLOCK
    while True:
        if pos + BLOCK > size_total:
            raise TarFormatError(f"archive truncated: no end-of-archive marker before {size_total} bytes")
        hdr = src.read_range(pos, pos + BLOCK - 1)
        if hdr == zero:
            return
        h = parse_header(hdr, pos)
        data = pos + BLOCK
        size = paxsize if paxsize is not None else h["size"]
        nxt = data + (h["size"] + BLOCK - 1) // BLOCK * BLOCK
        t = h["typeflag"]
        if t == "L":
            longname = src.read_range(data, data + h["size"] - 1).split(b"\0")[0].decode("utf-8", "replace")
        elif t in ("x", "g"):
            rec = src.read_range(data, data + h["size"] - 1).decode("utf-8", "replace")
            for line in rec.split("\n"):
                m = re.match(r"\d+ (\w+)=(.*)", line)
                if m and m.group(1) == "path":
                    longname = m.group(2)
                elif m and m.group(1) == "size":
                    paxsize = int(m.group(2))
        else:
            full = longname or h["name"]
            if t in ("0", "\0", "7"):
                nxt = data + (size + BLOCK - 1) // BLOCK * BLOCK
                if nxt > size_total:
                    raise TarFormatError(f"member {full} extends beyond the archive")
                yield TarMember(full, pos, data, size, h["mtime"], t)
            longname, paxsize = None, None
        pos = nxt


def verify_member_header(src: ByteSource, m: TarMember) -> None:
    """Re-read one member's own header and check checksum, name and size (cheap per-scene guard)."""
    h = parse_header(src.read_range(m.header_offset, m.header_offset + BLOCK - 1), m.header_offset)
    if h["typeflag"] in ("0", "\0", "7"):
        if h["name"].rsplit("/", 1)[-1] != m.basename and len(m.name) < 100:
            raise TarFormatError(f"header name {h['name']} != {m.name}")
        if h["size"] != m.size:
            raise TarFormatError(f"header size {h['size']} != {m.size}")


def parse_scene_name(name: str) -> dict | None:
    """Split a CM SAF level-2 file name, e.g. ``CPPin20220112000000405SVMSGI1MD.nc``."""
    m = SCENE_RE.search(name.rsplit("/", 1)[-1])
    if not m:
        return None
    d = m.groupdict()
    t = d["time"]
    d["nominal_time"] = f"{t[0:4]}-{t[4:6]}-{t[6:8]}T{t[8:10]}:{t[10:12]}:{t[12:14]}"
    return d
