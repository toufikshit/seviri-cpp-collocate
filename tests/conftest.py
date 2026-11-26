"""Synthetic CLAAS-3-like scenes (full 3712 x 3712 MSG grid, NetCDF4, gzip chunks of 1856) for unit tests."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.pop("PYTEST_CURRENT_TEST", None)

N = 3712
DX = 8.38433311379505e-05
A, B, H = 6378169.0, 6356583.8, 35785831.0
CPH_EXT_MEANINGS = "clear not_used not_used water supercooled not_used opaque_ice cirrus overlap overshooting_convection"


def axes():
    x = -0.15561322259210275 + DX * np.arange(N)
    y = 0.15561322259210275 - DX * np.arange(N)
    return x, y


def write_scene(path, time="2022-01-12T12:00:00", lon0=0.0, cph_ext=None, cot=None, cth=None, product="CPP",
                sat_lon=None, sat_alt=None, extra_attrs=None):
    """Write a CLAAS-like scene. Arrays default to constants; ``cth`` (m) makes a CTX-like file instead."""
    import netCDF4

    x, y = axes()
    t = np.datetime64(time, "s")
    days = (t - np.datetime64("1970-01-01T00:00:00", "s")) / np.timedelta64(86400, "s")
    d = netCDF4.Dataset(path, "w", format="NETCDF4")
    d.title = f"synthetic {product}"
    d.id = "DOI:10.5676/EUM_SAF_CM/CLAAS/V003"
    d.product_version = "3.0"
    d.platform = "Earth Observation Satellites > METEOSAT > METEOSAT-11"
    d.time_coverage_start = str(t) + "Z"
    d.time_coverage_end = str(t + np.timedelta64(15, "m")) + "Z"
    d.CMSAF_L2_processor = "synthetic"
    for k, v in (extra_attrs or {}).items():
        setattr(d, k, v)
    d.createDimension("time", 1)
    d.createDimension("x", N)
    d.createDimension("y", N)
    tv = d.createVariable("time", "f8", ("time",))
    tv.units = "days since 1970-01-01"
    tv[:] = days
    xv = d.createVariable("x", "f8", ("x",))
    xv.units = "radian"
    xv[:] = x
    yv = d.createVariable("y", "f8", ("y",))
    yv.units = "radian"
    yv[:] = y
    p = d.createVariable("projection", "i1")
    p.grid_mapping_name = "geostationary"
    p.perspective_point_height = H
    p.semi_major_axis = A
    p.semi_minor_axis = B
    p.longitude_of_projection_origin = lon0
    p.latitude_of_projection_origin = 0.0
    p.sweep_angle_axis = "y"
    for nm, dt, val in (("record_status", "i1", 0), ("platform_flag", "i1", 4), ("georef_offset_corrected", "i1", 1)):
        v = d.createVariable(nm, dt, ("time",))
        v[:] = val
    for nm, val in (("subsatellite_lon", lon0 if sat_lon is None else sat_lon), ("subsatellite_lat", 0.0),
                    ("subsatellite_alt", H if sat_alt is None else sat_alt)):
        v = d.createVariable(nm, "f8", ("time",))
        v[:] = val

    def gridvar(name, data, fill, **attrs):
        v = d.createVariable(name, data.dtype, ("time", "y", "x"), zlib=True, complevel=1, chunksizes=(1, 1856, 1856),
                             fill_value=fill)
        v.set_auto_maskandscale(False)
        for k, a in attrs.items():
            setattr(v, k, a)
        v[0] = data

    # disk mask from the inverse navigation (fill off-disk like CM SAF)
    from seviri_cpp_collocate.satellite.projection import GeosGrid
    g = GeosGrid(A, B, H, lon0, x, y)
    X, Y = np.meshgrid(x, y)
    lat, _ = g.inverse(X, Y)
    off = ~np.isfinite(lat)
    if product == "CPP":
        ce = np.full((N, N), 3, np.int16) if cph_ext is None else cph_ext.astype(np.int16).copy()
        ce[off] = -1
        gridvar("cph_ext", ce, np.int16(-1), flag_values=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.int16),
                flag_meanings=CPH_EXT_MEANINGS, long_name="Extended Cloud Phase", units="1",
                valid_range=np.array([0, 9], np.int16), add_offset=0.0, scale_factor=1.0)
        cp = np.select([ce == 0, np.isin(ce, [3, 4]), np.isin(ce, [6, 7, 8, 9])], [0, 1, 2], -1).astype(np.int16)
        gridvar("cph", cp, np.int16(-1), flag_values=np.array([0, 1, 2], np.int16), flag_meanings="clear liquid ice",
                units="1", valid_range=np.array([0, 2], np.int16), add_offset=0.0, scale_factor=1.0)
        co = np.full((N, N), 1234, np.int16) if cot is None else cot.astype(np.int16).copy()
        co[off] = -1
        co[ce == 0] = -1
        gridvar("cot", co, np.int16(-1), units="1", valid_range=np.array([0, 32767], np.int16), add_offset=0.0,
                scale_factor=0.01, long_name="Cloud Optical Thickness")
        cw = np.where(ce > 0, 500, -1).astype(np.int16)
        gridvar("cwp", cw, np.int16(-1), units="kg/m2", valid_range=np.array([0, 32767], np.int16), add_offset=0.0,
                scale_factor=0.0002)
        for nm in ("cre", "cdnc", "cgt"):
            gridvar(nm, np.where(ce > 0, 100, -1).astype(np.int16), np.int16(-1), units="1",
                    valid_range=np.array([0, 32767], np.int16), add_offset=0.0, scale_factor=1.0)
        pf = np.where(off, 0, 33).astype(np.uint16)
        gridvar("processing_flag", pf, np.uint16(0), flag_meanings="a b c d e f")
    else:
        ct = np.full((N, N), -1, np.int16) if cth is None else np.where(np.isfinite(cth), np.rint(cth), -1).astype(np.int16)
        ct[off] = -1
        gridvar("cth", ct, np.int16(-1), units="m", valid_range=np.array([0, 32767], np.int16), add_offset=0.0,
                scale_factor=1.0, long_name="cloud top height")
    d.close()
    return Path(path)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("synth")


@pytest.fixture(scope="session")
def scene_const(synth_dir):
    """Uniform water cloud scene (cph_ext=3 everywhere on disk)."""
    return write_scene(synth_dir / "CPPin20220112120000405SVMSGI1MD.nc")


@pytest.fixture(scope="session")
def grid(scene_const):
    from seviri_cpp_collocate.satellite.product_reader import Scene
    with Scene(scene_const) as s:
        return s.grid
