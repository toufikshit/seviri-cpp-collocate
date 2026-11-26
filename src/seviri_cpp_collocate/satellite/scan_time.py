"""Effective SEVIRI observation time of a pixel, and matching to user intervals without silent rounding.

Conventions (from the files and CM SAF documentation, not assumed):

* the scene's nominal time is the ``time`` variable = ``time_coverage_start`` (checked equal when the scene is
  opened); ``time_coverage_end`` = start + 15 min is the end of the repeat cycle, not the pixel time;
* the CM SAF CLAAS-3 auxiliary file gives ``acq_time`` in "seconds since nominal scan timestamp", constant along
  each image row ("Scanning direction is South to North"): 26.8 s at the southern disk edge, 388.3 s at the
  equator, 749.9 s at the northern edge. The per-row table is shipped in ``data/acq_time_by_row.csv``;
* effective observation time = nominal time + acq_time[row].

The table applies to the 3712 x 3712 full-disk CLAAS grid (both georef_offset flags give identical rows).
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np

SLOT = np.timedelta64(15, "m")


@lru_cache(maxsize=1)
def acq_time_table() -> np.ndarray:
    with resources.files("seviri_cpp_collocate.data").joinpath("acq_time_by_row.csv").open("r") as f:
        return np.loadtxt(f, comments="#")


def scan_offset_seconds(row, n_rows: int = 3712) -> np.ndarray:
    """Seconds after the nominal scene time at which image ``row`` was scanned (NaN off-disk / invalid rows)."""
    tab = acq_time_table()
    if n_rows != tab.size:
        raise ValueError(f"scan-time table is for {tab.size} rows, grid has {n_rows}")
    row = np.asarray(row)
    ok = (row >= 0) & (row < tab.size)
    return np.where(ok, tab[np.clip(row, 0, tab.size - 1)], np.nan)


def observation_time(nominal: np.datetime64, row, n_rows: int = 3712):
    """(effective time as datetime64[ms], offset seconds) for pixels on image ``row``."""
    off = scan_offset_seconds(row, n_rows)
    ms = np.where(np.isfinite(off), np.rint(off * 1000.0), 0).astype("int64")
    t = np.datetime64(nominal, "ms") + ms.astype("timedelta64[ms]")
    t = np.where(np.isfinite(off), t, np.datetime64("NaT", "ms"))
    return t, off


def interval_start(t, freq_minutes: int = 15, origin: str = "1970-01-01T00:00:00"):
    """Start of the user interval [k*freq, (k+1)*freq) that CONTAINS ``t`` (floor, never round-to-nearest)."""
    t = np.asarray(t, dtype="datetime64[ms]")
    o = np.datetime64(origin, "ms")
    step = np.timedelta64(int(freq_minutes * 60000), "ms")
    k = (t - o) // step
    out = o + k * step
    return np.where(np.isnat(t), np.datetime64("NaT", "ms"), out)


def interval_label(t, freq_minutes: int = 15, label: str = "start", origin: str = "1970-01-01T00:00:00"):
    """Label of the interval containing ``t`` under the user's convention ('start', 'end' or 'centre')."""
    s = interval_start(t, freq_minutes, origin)
    step = np.timedelta64(int(freq_minutes * 60000), "ms")
    if label == "start":
        return s
    if label == "end":
        return s + step
    if label in ("centre", "center"):
        return s + step // 2
    raise ValueError("label must be 'start', 'end' or 'centre'")
