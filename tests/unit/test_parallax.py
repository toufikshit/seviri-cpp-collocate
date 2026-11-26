import numpy as np
import pandas as pd
import pytest

from seviri_cpp_collocate.extraction import engine
from seviri_cpp_collocate.extraction.cth import CTHCallable
from seviri_cpp_collocate.extraction.run import run
from seviri_cpp_collocate.satellite import parallax as PX
from seviri_cpp_collocate.satellite.parallax import MissingCTHError
from tests.conftest import write_scene

T_LAT, T_LON = 50.0, 10.0
CLOUD_H = 10000.0


def test_zero_height_zero_displacement(grid):
    sat = grid.satellite_ecef()
    lat = np.array([50.0, -30.0, 0.0])
    lon = np.array([10.0, 20.0, -40.0])
    la, lo, x, y, v = PX.apparent_position(grid, sat, lat, lon, 0.0)
    assert v.all() and np.allclose(la, lat) and np.allclose(lo, lon)
    la, lo, x, y, v = PX.apparent_position(grid, sat, lat, lon, 1.0)  # 1 m cloud
    _, _, d = PX.displacement_km(grid, lat, lon, la, lo)
    assert np.all(d < 0.01)


def test_response_to_height_and_geometry(grid):
    sat = grid.satellite_ecef()
    lat = np.array([10.0, 30.0, 50.0, 60.0])
    lon = np.zeros(4)
    d = []
    for H in (2000.0, 6000.0, 10000.0):
        la, lo, *_ = PX.apparent_position(grid, sat, lat, lon, H)
        dE, dN, dd = PX.displacement_km(grid, lat, lon, la, lo)
        assert np.all(dN > 0)  # northern hemisphere: apparent position further from the sub-satellite point
        d.append(dd)
    d = np.array(d)
    assert np.all(np.diff(d, axis=0) > 0)      # grows with height
    assert np.all(np.diff(d[2]) > 0)           # grows with viewing zenith angle
    vza, _ = grid.viewing_geometry(lat, lon)
    flat = 10.0 * np.tan(np.radians(vza))     # flat-Earth H*tan(VZA) is a close lower-order estimate
    assert np.all(np.abs(d[2] - flat) / flat < 0.1)
    # southern hemisphere: displaced southwards
    la, lo, *_ = PX.apparent_position(grid, sat, -50.0, 0.0, 10000.0)
    assert la < -50.0


def test_hidden_cloud_top_invalid(grid):
    sat = grid.satellite_ecef()
    *_, v = PX.apparent_position(grid, sat, 0.0, 81.0, 12000.0)
    assert not v  # beyond the limb


def test_agreement_with_satpy(grid):
    pytest.importorskip("satpy")
    from satpy.modifiers.parallax import get_parallax_corrected_lonlats
    sat = grid.satellite_ecef()
    rng = np.random.default_rng(5)
    lat = rng.uniform(-60, 60, 300)
    lon = rng.uniform(-50, 50, 300)
    vza, _ = grid.viewing_geometry(lat, lon)
    for H in (2000.0, 8000.0, 14000.0):
        la, lo, _, _, v = PX.apparent_position(grid, sat, lat, lon, H)
        v &= vza < 75.0
        clon, clat = get_parallax_corrected_lonlats(0.0, 0.0, grid.h, lo, la, H)
        _, _, err = PX.displacement_km(grid, lat[v], lon[v], np.asarray(clat)[v], np.asarray(clon)[v])
        _, _, disp = PX.displacement_km(grid, lat[v], lon[v], la[v], lo[v])
        # Satpy (spherical Earth) undoes our exact ellipsoidal displacement to <= 2 % (+50 m) for VZA < 75 deg
        assert np.all(err < 0.02 * disp + 0.05), (H, float(err.max()))


def _cloud_scene(tmpdir, radius_km=5.0, H=CLOUD_H, cls=9, center=(T_LAT, T_LON)):
    """Render a cylindrical cloud of top height H over a true ground disc into CPP + CTX files, using only the
    forward model (every ground point of the disc -> apparent pixel)."""
    from pyproj import Geod
    from seviri_cpp_collocate.satellite.product_reader import Scene
    base = write_scene(tmpdir / "base.nc")
    with Scene(base) as s:
        g = s.grid
        sat = s.satellite_ecef()[0]
    gd = Geod(ellps="WGS84")
    rr = np.linspace(0, radius_km, 60)
    az = np.linspace(0, 360, 240, endpoint=False)
    R, AZ = np.meshgrid(rr, az)
    lon, lat, _ = gd.fwd(np.full(R.size, center[1]), np.full(R.size, center[0]), AZ.ravel(), R.ravel() * 1e3)
    *_, x, y, v = PX.apparent_position(g, sat, lat, lon, H)
    r, c, ins = g.angles_to_pixel(x[v], y[v])
    ce = np.zeros((3712, 3712), np.int16)
    cth = np.full((3712, 3712), np.nan)
    ce[r, c] = cls
    cth[r, c] = H
    cpp = write_scene(tmpdir / "CPPin20220112120000405SVMSGI1MD.nc", cph_ext=ce)
    ctx = write_scene(tmpdir / "CTXin20220112120000405SVMSGI1MD.nc", product="CTX", cth=cth)
    return cpp, ctx, g


@pytest.fixture(scope="module")
def cloud(tmp_path_factory):
    d = tmp_path_factory.mktemp("cloud")
    return _cloud_scene(d)


def _cth_from(ctx_path):
    from seviri_cpp_collocate.satellite.product_reader import Scene
    sc = Scene(ctx_path)

    def f(scene, r, c):
        v, ok = sc.read_pixels(["cth"], r, c)["cth"]
        return np.where(ok, v, np.nan)
    return CTHCallable(f, description="synthetic CTX")


def test_inversion_assigns_cloud_over_target(cloud, tmp_path):
    cpp, ctx, g = cloud
    from pyproj import Geod
    gd = Geod(ellps="WGS84")
    # T: under the cloud. T2: 15 km north (inside the apparent "shadow" region, but no cloud above). T3: far, clear.
    lo2, la2, _ = gd.fwd(T_LON, T_LAT, 0.0, 15600.0)
    pts = pd.DataFrame(dict(site_id=["T", "T2", "T3"], latitude=[T_LAT, la2, 45.0], longitude=[T_LON, lo2, 5.0],
                            altitude_m=[0.0, 0.0, 0.0]))
    s = run([cpp], tmp_path / "out", points=pts, cfg=engine.ExtractConfig(parallax="cth", cth_perturbation_m=500.0),
            cth_source=_cth_from(ctx), workers=1, log=lambda *a: None)
    import xarray as xr
    ds = xr.load_dataset(s["points_file"], mask_and_scale=False)
    st = ds.parallax_status.values[:, 0]
    ce = ds.cph_ext.values[:, 0]
    ce_nat = ds.cph_ext_native.values[:, 0]
    # the cloud over T is found although T's native pixel is clear
    assert ce_nat[0] == 0 and ce[0] == 9 and PX.STATUS[int(st[0])] == "corrected"
    assert ds.cloud_true_offset_km.values[0, 0] < 3.0
    assert abs(ds.cth_m.values[0, 0] - CLOUD_H) < 1
    assert ds.parallax_shift_km.values[0, 0] > 8.0
    # T2 sees the displaced cloud natively but nothing is above it -> flagged, never silently "corrected"
    assert ce_nat[1] == 9 and PX.STATUS[int(st[1])] in ("unresolved", "near_consistent")
    # T3 clear
    assert ce[2] == 0 and PX.STATUS[int(st[2])] == "clear"


def test_zero_cth_equals_native(tmp_path):
    cpp = write_scene(tmp_path / "CPPin20220112120000405SVMSGI1MD.nc")
    pts = pd.DataFrame(dict(site_id=["a", "b"], latitude=[50.0, -20.0], longitude=[10.0, 25.0]))
    src = CTHCallable(lambda scene, r, c: np.zeros(len(r)))
    s = run([cpp], tmp_path / "o", points=pts, cfg=engine.ExtractConfig(parallax="cth"), cth_source=src, workers=1,
            log=lambda *a: None)
    import xarray as xr
    ds = xr.load_dataset(s["points_file"], mask_and_scale=False)
    assert np.array_equal(ds.pixel_row.values, ds.native_row.values)
    assert np.array_equal(ds.pixel_col.values, ds.native_col.values)
    assert np.all(ds.parallax_shift_km.values < 1e-6)


def test_no_silent_correction_without_cth(scene_const, tmp_path):
    pts = pd.DataFrame(dict(site_id=["a"], latitude=[50.0], longitude=[10.0]))
    with pytest.raises(MissingCTHError):
        run([scene_const], tmp_path / "o", points=pts, cfg=engine.ExtractConfig(parallax="cth"), workers=1,
            log=lambda *a: None)
    # a CTH source that has no file for the scene -> the scene FAILS (recorded), it is not processed natively
    from seviri_cpp_collocate.extraction.cth import CTHDirectory
    (tmp_path / "emptyctx").mkdir()
    s = run([scene_const], tmp_path / "o2", points=pts, cfg=engine.ExtractConfig(parallax="cth"),
            cth_source=CTHDirectory(tmp_path / "emptyctx"), workers=1, log=lambda *a: None)
    assert s["failed"] == [scene_const.name] and "points_file" not in s


def test_cth_perturbation_and_sensitivity(cloud, tmp_path):
    cpp, ctx, g = cloud
    pts = pd.DataFrame(dict(site_id=["T"], latitude=[T_LAT], longitude=[T_LON]))
    cfg = engine.ExtractConfig(parallax="sensitivity", sensitivity_heights_m=(0.0, 5000.0, 10000.0, 15000.0))
    s = run([cpp], tmp_path / "sens", points=pts, cfg=cfg, workers=1, log=lambda *a: None)
    import xarray as xr
    ds = xr.load_dataset(s["points_file"], mask_and_scale=False)
    ce = ds.cph_ext_sens.values[0, 0]
    assert ce[0] == 0 and ce[2] == 9  # height 0 -> native (clear); 10 km -> the cloud
    assert ds.sens_row.values[0, 0, 0] == ds.native_row.values[0, 0]
    assert ds.sens_n_classes.values[0, 0] >= 2
    # a 6 km height change moves the apparent position ~9 km at 50N (> the ~5.6 km N-S pixel spacing)
    sat = g.satellite_ecef()
    prof = PX.height_profile(g, sat, np.array([T_LAT]), np.array([T_LON]))
    r, c, v = PX.sensitivity_pixels(prof, [7000.0, 10000.0, 13000.0])
    assert (r[0, 0], c[0, 0]) != (r[0, 2], c[0, 2])
    assert r[0, 2] <= r[0, 1] <= r[0, 0]  # moves north (smaller row) with height


def test_profile_interpolation_matches_direct(grid):
    sat = grid.satellite_ecef()
    lat = np.array([50.0, -35.0, 10.0])
    lon = np.array([10.0, 20.0, -30.0])
    prof = PX.height_profile(grid, sat, lat, lon, np.array([500.0, 0.0, 1500.0]))
    H = np.array([[3333.0], [7777.0], [12345.0]])
    rf, cf, v = prof.at(H)
    _, _, x, y, vv = PX.apparent_position(grid, sat, lat[:, None], lon[:, None], H + np.array([[500.0], [0.0], [1500.0]]))
    r2, c2 = grid.fractional_index(x, y)
    assert np.max(np.abs(rf - r2)) < 1e-3 and np.max(np.abs(cf - c2)) < 1e-3
