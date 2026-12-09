"""Read CM SAF SEVIRI level-2 scenes (CPP; also CTX for cloud-top height) with h5py.

A scene is opened once; :meth:`Scene.read_pixels` returns the values of many variables at many pixels in one
pass (one bounding-box read per variable and needed chunk), so thousands of targets cost about the same as one.

Decoding rules
* categorical variables (those with ``flag_values``): raw integer codes are kept; ``_FillValue`` and codes not in
  ``valid_range`` become the fill code (never a valid class);
* bit-field variables (``processing_flag``): raw unsigned integers;
* continuous variables: ``raw * scale_factor + add_offset``; ``_FillValue`` and values outside ``valid_range``
  become NaN *before* scaling, so fills can never turn into valid numbers.
"""
from __future__ import annotations

import datetime as dt
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cloud_classes import MissingVariableError, check_cph_ext_attrs, parse_flags
from .projection import GeosGrid

DEFAULT_VARIABLES = ("cph_ext", "cph", "cot", "cwp", "cre", "cdnc", "cgt", "processing_flag")
SCALAR_VARS = ("record_status", "platform_flag", "subsatellite_lon", "subsatellite_lat", "subsatellite_alt",
               "georef_offset_corrected")
GLOBAL_KEYS = ("title", "id", "product_version", "platform", "time_coverage_start", "time_coverage_end",
               "CMSAF_L2_processor", "CMSAF_reprocessing_software", "date_created", "filename", "variable_id",
               "CMSAF_proj4_params", "license")


def _a(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "SO":
            return [x.decode() if isinstance(x, bytes) else x for x in v.ravel()]
        if v.size == 1 and v.ndim <= 1 and v.dtype.kind not in "iu":
            return v.item()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _attrs(obj) -> dict:
    return {k: _a(v) for k, v in obj.attrs.items() if k not in ("DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME",
                                                                "_Netcdf4Dimid", "_Netcdf4Coordinates")}


@dataclass
class VariableInfo:
    name: str
    dtype: str
    shape: tuple
    attrs: dict
    kind: str  # 'categorical' | 'bitfield' | 'continuous'
    fill: float | int | None
    scale: float = 1.0
    offset: float = 0.0
    valid_range: tuple | None = None
    flags: dict = field(default_factory=dict)


def classify_variable(name: str, dtype, attrs: dict) -> VariableInfo:
    flags = parse_flags(attrs) if "flag_values" in attrs else {}
    kind = "categorical" if flags else ("bitfield" if "flag_meanings" in attrs or "flag_masks" in attrs else "continuous")
    vr = attrs.get("valid_range")
    vr = tuple(np.ravel(vr).tolist()) if vr is not None else None
    fill = attrs.get("_FillValue")
    fill = np.ravel(fill)[0].item() if fill is not None else None
    return VariableInfo(name, str(np.dtype(dtype)), (), attrs, kind, fill, float(attrs.get("scale_factor", 1.0)),
                        float(attrs.get("add_offset", 0.0)), vr, flags)


def decode(info: VariableInfo, raw: np.ndarray):
    """Decode raw stored values. Returns (values, valid_mask)."""
    raw = np.asarray(raw)
    bad = np.zeros(raw.shape, bool)
    if info.fill is not None:
        bad |= raw == info.fill
    if info.valid_range is not None:
        bad |= (raw < info.valid_range[0]) | (raw > info.valid_range[1])
    if info.kind == "categorical":
        fill = info.fill if info.fill is not None else -1
        out = np.where(bad, fill, raw).astype(np.int16 if raw.dtype.itemsize <= 2 else np.int32)
        return out, ~bad
    if info.kind == "bitfield":
        return raw.astype(np.int64), ~bad
    out = raw.astype(np.float64) * info.scale + info.offset
    out[bad] = np.nan
    return out, ~bad


class Scene:
    """One CM SAF level-2 SEVIRI scene file (path or file-like object)."""

    def __init__(self, source, name: str | None = None):
        import h5py

        self._src = source
        self.name = name or (Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "scene"))
        self.h5 = h5py.File(source, "r")
        h = self.h5
        self.attrs = {k: _a(v) for k, v in h.attrs.items() if k in GLOBAL_KEYS or k.startswith("CMSAF_")}
        if "projection" not in h or "x" not in h or "y" not in h:
            raise MissingVariableError(f"{self.name}: projection/x/y missing")
        self.grid = GeosGrid.from_attrs(_attrs(h["projection"]), h["x"][:], h["y"][:])
        self.scalars = {}
        for v in SCALAR_VARS:
            if v in h:
                val = np.ravel(h[v][()])
                self.scalars[v] = val[0].item() if val.size else None
        tattrs = _attrs(h["time"]) if "time" in h else {}
        self.time_units = str(tattrs.get("units", ""))
        self.time_value = float(np.ravel(h["time"][()])[0]) if "time" in h else np.nan
        self.nominal_time = self._nominal_time()
        self.variables = {}
        for k, d in h.items():
            if isinstance(d, h5py.Dataset) and d.ndim == 3 and d.shape[1:] == self.grid.shape:
                vi = classify_variable(k, d.dtype, _attrs(d))
                vi.shape = d.shape
                self.variables[k] = vi

    # ----------------------------------------------------------------------------------------- metadata
    def _nominal_time(self) -> np.datetime64:
        """Nominal slot time = ``time`` variable decoded with its units; must equal ``time_coverage_start``."""
        t = None
        if self.time_units.startswith("days since 1970-01-01") and np.isfinite(self.time_value):
            t = np.datetime64("1970-01-01T00:00:00", "ms") + np.timedelta64(int(round(self.time_value * 86400000)), "ms")
        tcs = self.attrs.get("time_coverage_start")
        t2 = np.datetime64(str(tcs).replace("Z", ""), "ms") if tcs else None
        if t is not None and t2 is not None and t != t2:
            raise ValueError(f"{self.name}: time variable {t} != time_coverage_start {t2}")
        if t is None and t2 is None:
            raise ValueError(f"{self.name}: no time information")
        return (t if t is not None else t2).astype("datetime64[s]")

    @property
    def platform_id(self) -> str:
        f = self.scalars.get("platform_flag")
        return {1: "MSG1", 2: "MSG2", 3: "MSG3", 4: "MSG4"}.get(f, "unknown")

    def satellite_ecef(self):
        """Actual satellite position from the file (falls back to nominal when the scalars are missing/NaN)."""
        lon = self.scalars.get("subsatellite_lon")
        lat = self.scalars.get("subsatellite_lat")
        alt = self.scalars.get("subsatellite_alt")
        if lon is None or not np.isfinite(lon) or alt is None or not np.isfinite(alt):
            return self.grid.satellite_ecef(), "nominal"
        return self.grid.satellite_ecef(lon, lat if lat is not None and np.isfinite(lat) else 0.0, alt), "actual"

    def provenance(self) -> dict:
        p = {k: self.attrs.get(k) for k in ("id", "product_version", "platform", "time_coverage_start",
                                            "time_coverage_end", "CMSAF_L2_processor", "date_created")}
        p.update(file=self.name, platform_id=self.platform_id, grid_signature=self.grid.signature,
                 **{k: self.scalars.get(k) for k in SCALAR_VARS})
        return p

    def require(self, names) -> None:
        missing = [n for n in names if n not in self.variables]
        if missing:
            raise MissingVariableError(f"{self.name} (product_version {self.attrs.get('product_version')}, "
                                       f"{self.attrs.get('id')}): missing variable(s) {missing}; available: "
                                       f"{sorted(self.variables)}")
        if "cph_ext" in names:
            check_cph_ext_attrs(self.variables["cph_ext"].attrs, self.name)

    # ----------------------------------------------------------------------------------------- data
    def read_pixels(self, variables, rows, cols, method: str = "bbox") -> dict:
        """Decoded values of ``variables`` at pixels (rows, cols) -> {var: (values, valid)}.

        ``method='bbox'`` reads one bounding box per chunk-row/column block (local files); ``'prefix'`` inflates only
        the compressed prefix of each needed chunk up to the last needed row (remote streaming, gzip int layouts).
        """
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        self.require(variables)
        out = {}
        if rows.size == 0:
            for v in variables:
                out[v] = decode(self.variables[v], np.zeros(0, dtype=self.h5[v].dtype))
            return out
        for v in variables:
            d = self.h5[v]
            raw = None
            if method == "prefix":
                try:
                    raw = _read_prefix(d, self._src, rows, cols)
                except _PrefixUnsupported:
                    raw = None
            if raw is None:
                raw = _read_bbox(d, rows, cols)
            out[v] = decode(self.variables[v], raw)
        return out

    def read_full(self, variable: str) -> np.ndarray:
        self.require([variable])
        return self.h5[variable][0]

    def close(self):
        try:
            self.h5.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _read_bbox(d, rows, cols):
    """Values at (rows, cols) from the first time step; reads one bounding box per touched chunk block."""
    ck = d.chunks[1:] if d.chunks else d.shape[1:]
    out = np.empty(rows.size, dtype=d.dtype)
    br, bc = rows // ck[0], cols // ck[1]
    key = br * 100000 + bc
    for k in np.unique(key):
        sel = key == k
        r, c = rows[sel], cols[sel]
        r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
        blk = d[0, r0:r1, c0:c1]
        out[sel] = blk[r - r0, c - c0]
    return out


class _PrefixUnsupported(Exception):
    pass


def _read_prefix(d, src, rows, cols):
    """Inflate only the leading part of each needed gzip chunk (no shuffle, filter_mask 0) up to the last needed row.

    Used when the file is a remote byte source: it transfers only the compressed bytes before the needed rows.
    """
    import h5py

    if d.chunks is None or d.compression != "gzip" or d.shuffle or d.dtype.itemsize not in (1, 2, 4, 8):
        raise _PrefixUnsupported
    if not hasattr(src, "read_range"):
        raise _PrefixUnsupported
    ckr, ckc = d.chunks[1:]
    item = d.dtype.itemsize
    dt_ = d.dtype.newbyteorder("<") if d.dtype.byteorder in ("=", "|") else d.dtype
    out = np.empty(rows.size, dtype=d.dtype)
    for cr in np.unique(rows // ckr):
        for cc in np.unique(cols[rows // ckr == cr] // ckc):
            sel = (rows // ckr == cr) & (cols // ckc == cc)
            info = d.id.get_chunk_info_by_coord((0, int(cr) * ckr, int(cc) * ckc))
            if info.filter_mask != 0 or info.byte_offset is None:
                raise _PrefixUnsupported
            need = (int((rows[sel] % ckr).max()) + 1) * ckc * item
            dec = zlib.decompressobj()
            buf, pos, end, step = bytearray(), info.byte_offset, info.byte_offset + info.size, 1 << 20
            while len(buf) < need and pos < end:
                hi = min(end, pos + step) - 1
                buf += dec.decompress(src.read_range(pos, hi))
                pos = hi + 1
                step = min(step * 2, 8 << 20)
            if len(buf) < need:
                raise ValueError(f"{d.name}: chunk shorter than needed")
            arr = np.frombuffer(bytes(buf[:need]), dtype=dt_).reshape(-1, ckc)
            out[sel] = arr[rows[sel] % ckr, cols[sel] % ckc]
    _ = h5py
    return out


def open_scene(path_or_obj, name=None) -> Scene:
    """A scene file, or a scene inside a crop file given as ``<file>.crop.h5/<scene name>`` (see :mod:`..crops`)."""
    if isinstance(path_or_obj, (str, Path)):
        from ..crops import CropScene, is_crop_scene_path
        if is_crop_scene_path(path_or_obj):
            p = Path(path_or_obj)
            return CropScene(p.parent, p.name, name)
    return Scene(path_or_obj, name)


def nominal_time_from_name(name: str) -> np.datetime64 | None:
    from ..cmsaf.tar_index import parse_scene_name
    p = parse_scene_name(name)
    return np.datetime64(p["nominal_time"], "s") if p else None


def utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
