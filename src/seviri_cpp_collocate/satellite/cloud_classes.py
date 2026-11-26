"""CM SAF CLAAS-3 extended cloud phase (``cph_ext``): expected codes, checks against file attributes.

The codes are never re-mapped. Basic ``cph`` (clear/liquid/ice) is a different variable and is never used as a
substitute for ``cph_ext``; a file without ``cph_ext`` raises :class:`MissingVariableError`.
"""
from __future__ import annotations

import numpy as np

#: flag_values/flag_meanings as written in CLAAS-3 (TCDR and ICDR) CPP files (verified on genuine files)
CPH_EXT_EXPECTED = {0: "clear", 1: "not_used", 2: "not_used", 3: "water", 4: "supercooled", 5: "not_used",
                    6: "opaque_ice", 7: "cirrus", 8: "overlap", 9: "overshooting_convection"}
#: codes that occur for valid pixels
CPH_EXT_VALID = (0, 3, 4, 6, 7, 8, 9)
#: the cloudy classes used by the downstream six-class Cloud k-R model (documentation only; no model here)
CPH_EXT_CLOUDY = (3, 4, 6, 7, 8, 9)
CPH_EXPECTED = {0: "clear", 1: "liquid", 2: "ice"}
#: cph_ext -> cph nesting (used only as a consistency check on the data, never to construct cph_ext)
CPH_EXT_TO_CPH = {0: 0, 3: 1, 4: 1, 6: 2, 7: 2, 8: 2, 9: 2}


class MissingVariableError(KeyError):
    """A required variable is absent from a product file (reported, never substituted)."""


class ClassCodeError(ValueError):
    """flag_values / flag_meanings in the file differ from the documented CLAAS-3 coding."""


def parse_flags(attrs: dict) -> dict[int, str]:
    vals = attrs.get("flag_values")
    means = attrs.get("flag_meanings")
    if vals is None or means is None:
        return {}
    if isinstance(means, bytes):
        means = means.decode()
    vals = [int(v) for v in np.ravel(vals)]
    means = str(means).split()
    if len(vals) != len(means):
        raise ClassCodeError(f"{len(vals)} flag_values but {len(means)} flag_meanings")
    return dict(zip(vals, means))


def check_cph_ext_attrs(attrs: dict, product: str = "") -> dict[int, str]:
    """Return the file's code table after checking it equals :data:`CPH_EXT_EXPECTED`."""
    flags = parse_flags(attrs)
    if flags != CPH_EXT_EXPECTED:
        raise ClassCodeError(f"{product}: cph_ext coding {flags} differs from the documented CLAAS-3 table "
                             f"{CPH_EXT_EXPECTED}; refusing to interpret the codes")
    fill = attrs.get("_FillValue")
    if fill is not None and int(np.ravel(fill)[0]) in flags:
        raise ClassCodeError(f"{product}: _FillValue {fill} collides with a class code")
    return flags


def class_counts(codes: np.ndarray, classes=CPH_EXT_VALID) -> dict[int, int]:
    codes = np.asarray(codes)
    return {int(c): int((codes == c).sum()) for c in classes}
