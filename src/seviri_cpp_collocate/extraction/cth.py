"""Cloud-top-height sources for the parallax correction.

CM SAF CLAAS CPP files do not contain cloud-top height; it is distributed in the separate cloud-top product
(CLAAS-3 ``CTX``: cloud top pressure/height/temperature) on the same native grid. A :class:`CTHDirectory` finds the
CTX scene with the same nominal time, checks that its navigation equals the CPP scene's, and returns heights in
metres (fill/invalid -> NaN). Without such a source the ``cth`` parallax mode raises
:class:`~seviri_cpp_collocate.satellite.parallax.MissingCTHError`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..cmsaf.tar_index import parse_scene_name
from ..satellite.parallax import MissingCTHError
from ..satellite.product_reader import Scene

UNITS_TO_M = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "km": 1000.0, "kilometer": 1000.0}


class CTHDirectory:
    """CTH from CM SAF cloud-top (CTX) NetCDF files in a directory, matched to CPP scenes by nominal time."""

    def __init__(self, directory, variable: str = "cth", reference: str = "sea_level", pattern: str = "CTX*.nc"):
        self.directory = Path(directory)
        self.variable = variable
        self.reference = reference
        self.index = {}
        for p in sorted(self.directory.rglob(pattern)):
            info = parse_scene_name(p.name)
            if info:
                self.index[np.datetime64(info["nominal_time"], "s")] = p
        self.description = f"CM SAF cloud-top files in {self.directory} (variable {variable}, reference {reference})"

    def for_scene(self, scene: Scene):
        p = self.index.get(scene.nominal_time)
        if p is None:
            raise MissingCTHError(f"no {self.variable} file for {scene.nominal_time} in {self.directory}")
        ctx = Scene(p)
        if ctx.grid.signature != scene.grid.signature:
            ctx.close()
            raise MissingCTHError(f"{p.name}: navigation differs from {scene.name}")
        if self.variable not in ctx.variables:
            ctx.close()
            raise MissingCTHError(f"{p.name}: variable {self.variable!r} missing; available {sorted(ctx.variables)}")
        info = ctx.variables[self.variable]
        units = str(info.attrs.get("units", "")).strip().lower()
        if units not in UNITS_TO_M:
            ctx.close()
            raise MissingCTHError(f"{p.name}: {self.variable} has unsupported units {units!r}")
        fac = UNITS_TO_M[units]

        def lookup(rows, cols):
            v, ok = ctx.read_pixels([self.variable], rows, cols)[self.variable]
            return np.where(ok, v * fac, np.nan)
        return lookup, dict(cth_file=p.name, cth_variable=self.variable, cth_units=units,
                            cth_reference=self.reference), ctx


class CTHCallable:
    """Wrap ``f(scene, rows, cols) -> metres`` (tests, external CTH such as NWC SAF CTTH already on the grid)."""

    def __init__(self, func, reference: str = "sea_level", description: str = "user callable"):
        self.func = func
        self.reference = reference
        self.description = description

    def for_scene(self, scene: Scene):
        return (lambda r, c: np.asarray(self.func(scene, r, c), float)), dict(
            cth_file=self.description, cth_variable="callable", cth_units="m", cth_reference=self.reference), None
