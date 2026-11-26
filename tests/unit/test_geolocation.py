import numpy as np
import pytest
from pyproj import Transformer

from seviri_cpp_collocate.satellite.projection import GeosGrid
from tests.conftest import A, B, H, axes


def test_forward_matches_proj(grid):
    rng = np.random.default_rng(1)
    lat = rng.uniform(-75, 75, 5000)
    lon = rng.uniform(-75, 75, 5000)
    x, y, vis = grid.forward(lat, lon)
    T = Transformer.from_crs("EPSG:4326", grid.proj4, always_xy=True)
    px, py = T.transform(lon, lat)
    ok = np.isfinite(px)
    assert np.array_equal(vis, ok)
    assert np.max(np.abs(x[ok] - px[ok] / grid.h)) < 1e-12
    assert np.max(np.abs(y[ok] - py[ok] / grid.h)) < 1e-12


def test_inverse_roundtrip_and_proj(grid):
    rng = np.random.default_rng(2)
    r = rng.integers(0, 3712, 3000)
    c = rng.integers(0, 3712, 3000)
    lat, lon = grid.pixel_center(r, c)
    ok = np.isfinite(lat)
    T = Transformer.from_crs(grid.proj4, "EPSG:4326", always_xy=True)
    plon, plat = T.transform(grid.x[c[ok]] * grid.h, grid.y[r[ok]] * grid.h)
    assert np.max(np.abs(plat - lat[ok])) < 1e-9 and np.max(np.abs(plon - lon[ok])) < 1e-9
    rr, cc, v = grid.latlon_to_pixel(lat[ok], lon[ok])
    assert v.all() and np.array_equal(rr, r[ok]) and np.array_equal(cc, c[ok])


def test_axis_orientation(grid):
    # row 0 is north, column 0 is west (CLAAS-3 storage)
    la1, _ = grid.pixel_center(1000, 1856)
    la2, _ = grid.pixel_center(2000, 1856)
    _, lo1 = grid.pixel_center(1856, 1000)
    _, lo2 = grid.pixel_center(1856, 2000)
    assert la1 > 0 > la2 and lo1 < 0 < lo2
    # CLAAS-3: the centre of pixel (1856, 1856) is the sub-satellite point (aux lat/lon = 0 there)
    la, lo = grid.pixel_center(1856, 1856)
    assert abs(la) < 1e-9 and abs(lo) < 1e-9
    r, c, v = grid.latlon_to_pixel(0.01, -0.01)
    assert v and r == 1856 and c == 1856
    r, c, v = grid.latlon_to_pixel(0.03, 0.03)  # > half a pixel (~1.5 km) north-east
    assert v and r == 1855 and c == 1857


def test_off_disk_and_edges(grid):
    r, c, v = grid.latlon_to_pixel([0.0, 0.0, 85.0, 0.0], [85.0, -85.0, 0.0, 0.0])
    assert list(v) == [False, False, False, True]
    lat, lon = grid.pixel_center(np.array([0, 0, 3711, 1856]), np.array([0, 3711, 3711, 1856]))
    assert np.isnan(lat[:3]).all() and np.isfinite(lat[3])
    # outside the stored grid -> invalid, never clipped to an edge pixel
    rr, cc, ins = grid.angles_to_pixel(np.array([0.2]), np.array([0.0]))
    assert not ins[0] and rr[0] == -1


def test_not_hard_coded_other_subsatellite_longitude():
    x, y = axes()
    g = GeosGrid(A, B, H, 41.5, x, y)
    rng = np.random.default_rng(3)
    lat = rng.uniform(-60, 60, 1000)
    lon = rng.uniform(-20, 100, 1000)
    xx, yy, vis = g.forward(lat, lon)
    T = Transformer.from_crs("EPSG:4326", g.proj4, always_xy=True)
    px, py = T.transform(lon, lat)
    ok = np.isfinite(px)
    assert np.array_equal(vis, ok)
    assert np.max(np.abs(xx[ok] - px[ok] / H)) < 1e-12
    la, lo = g.inverse(xx[ok], yy[ok])
    assert np.max(np.abs(la - lat[ok])) < 1e-8


def test_rejects_bad_projection():
    x, y = axes()
    with pytest.raises(ValueError):
        GeosGrid.from_attrs(dict(grid_mapping_name="geostationary", sweep_angle_axis="x", semi_major_axis=A,
                                 semi_minor_axis=B, perspective_point_height=H, longitude_of_projection_origin=0.0), x, y)
    with pytest.raises(ValueError):
        GeosGrid.from_attrs(dict(grid_mapping_name="latitude_longitude"), x, y)
    with pytest.raises(ValueError):  # non-uniform axis
        GeosGrid.from_attrs(dict(grid_mapping_name="geostationary", sweep_angle_axis="y", semi_major_axis=A,
                                 semi_minor_axis=B, perspective_point_height=H, longitude_of_projection_origin=0.0),
                            x ** 3 / x.max() ** 2, y)


def test_pixel_size_and_viewing_geometry(grid):
    dx, dy = grid.pixel_size_km(np.array([1856]), np.array([1856]))
    assert 2.9 < dx[0] < 3.3 and 2.9 < dy[0] < 3.3
    vza, _ = grid.viewing_geometry(np.array([0.0, 50.0]), np.array([0.0, 0.0]))
    assert vza[0] < 0.01 and 55 < vza[1] < 60


def test_all_targets_off_disk_give_fills(scene_const, tmp_path):
    import pandas as pd
    import xarray as xr
    from seviri_cpp_collocate.extraction.run import run
    pts = pd.DataFrame(dict(site_id=["far_east", "pole"], latitude=[0.0, 89.0], longitude=[120.0, 0.0]))
    s = run([scene_const], tmp_path / "o", points=pts, workers=1, log=lambda *a: None)
    ds = xr.load_dataset(s["points_file"], mask_and_scale=False, engine="h5netcdf")
    assert ds.cph_ext.values.tolist() == [[-1], [-1]] and ds.pixel_row.values.tolist() == [[-1], [-1]]
    assert np.isnan(ds.cot.values).all()
