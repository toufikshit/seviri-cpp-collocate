import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Geod

from seviri_cpp_collocate.extraction import engine
from seviri_cpp_collocate.extraction.run import run
from seviri_cpp_collocate.extraction.targets import TargetError, cmls_frame, midpoints, path_samples, points_frame
from tests.conftest import write_scene

G = Geod(ellps="WGS84")
BOUND_COL = 1900


@pytest.fixture(scope="module")
def split_scene(tmp_path_factory, grid):
    """West of column 1900: water (3); east: deep convection (9); cot = column index / 100."""
    d = tmp_path_factory.mktemp("split")
    ce = np.full((3712, 3712), 3, np.int16)
    ce[:, BOUND_COL:] = 9
    cot = np.tile(np.arange(3712, dtype=np.int16), (3712, 1))
    return write_scene(d / "CPPin20220112120000405SVMSGI1MD.nc", cph_ext=ce, cot=cot)


def _boundary_lon(grid, lat=0.0):
    xb = grid.x[0] + (BOUND_COL - 0.5) * grid.dx
    la, lo = grid.inverse(np.array([xb]), np.array([grid.y[1856]]))
    return float(lo[0])


def test_endpoint_checks():
    with pytest.raises(TargetError):
        cmls_frame(pd.DataFrame(dict(link_id=["a"], latitude_a=[95.0], longitude_a=[0.0], latitude_b=[1.0], longitude_b=[1.0])))
    with pytest.raises(TargetError, match="duplicate"):
        cmls_frame(pd.DataFrame(dict(link_id=["a", "a"], latitude_a=[1.0, 1], longitude_a=[0.0, 0],
                                     latitude_b=[1.0, 1], longitude_b=[1.1, 1.1])))
    df = cmls_frame(pd.DataFrame(dict(link_id=["a", "b", "c"], latitude_a=[1.0, 1.0, 1.0], longitude_a=[0.0, 0.0, 0.0],
                                      latitude_b=[1.0, 1.0, 1.0], longitude_b=[0.1, 0.0, 1.5], length_km=[20.0, 0.0, 167.0])))
    assert "stated_length" in df.endpoint_issues[0]
    assert "identical" in df.endpoint_issues[1]
    assert "length_>" in df.endpoint_issues[2]
    with pytest.raises(TargetError):
        points_frame(pd.DataFrame(dict(site_id=["x"], latitude=[0.0])))


def test_geodesic_sampling_weights_and_endpoints():
    df = cmls_frame(pd.DataFrame(dict(link_id=["short", "long"], latitude_a=[50.0, -10.0], longitude_a=[10.0, 30.0],
                                      latitude_b=[50.002, -10.3], longitude_b=[10.003, 30.4])))
    s, n = path_samples(df, step_km=0.2)
    assert n[0] == 20 and n[1] == int(np.ceil(df.length_geodesic_km[1] / 0.2))
    for i in range(2):
        m = s.owner == i
        assert abs(s.weight[m].sum() - 1.0) < 1e-12
        # first/last samples are half a segment from the endpoints, all on the geodesic
        L = df.length_geodesic_km[i]
        _, _, d0 = G.inv(df.longitude_a[i], df.latitude_a[i], s.lon[m][0], s.lat[m][0])
        assert abs(d0 / 1e3 - 0.5 * L / n[i]) < 1e-6
        _, _, dAB = G.inv(s.lon[m][:-1], s.lat[m][:-1], s.lon[m][1:], s.lat[m][1:])
        assert np.allclose(dAB / 1e3, L / n[i], rtol=1e-6)
        az1, _, _ = G.inv(np.full(m.sum(), df.longitude_a[i]), np.full(m.sum(), df.latitude_a[i]), s.lon[m], s.lat[m])
        assert np.ptp(az1) < 1e-6  # all samples on one geodesic from A
    mid = midpoints(df)
    _, _, da = G.inv(df.longitude_a, df.latitude_a, mid.lon, mid.lat)
    assert np.allclose(da / 1e3, df.length_geodesic_km / 2, rtol=1e-9)


def test_categorical_fractions_and_continuous_weights(split_scene, grid, tmp_path):
    lb = _boundary_lon(grid)
    lo_a, la_a, _ = G.fwd(lb, 0.0, 270.0, 12000.0)
    lo_b, la_b, _ = G.fwd(lb, 0.0, 90.0, 12000.0)
    lo_c, la_c, _ = G.fwd(lb, 0.0, 270.0, 30000.0)
    cm = pd.DataFrame(dict(link_id=["split", "west", "tiny"], latitude_a=[la_a, la_c, la_c],
                           longitude_a=[lo_a, lo_c, lo_c], latitude_b=[la_b, la_a, la_c + 0.001],
                           longitude_b=[lo_b, lo_a, lo_c + 0.001]))
    s = run([split_scene], tmp_path / "o", cmls=cm, cfg=engine.ExtractConfig(cml_profile=True), workers=1,
            log=lambda *a: None)
    ds = xr.load_dataset(s["cmls_file"], mask_and_scale=False)
    fr = ds.cph_ext_fraction.isel(time=0)
    cls = list(ds.cph_ext_class.values)
    f3, f9 = fr.values[0, cls.index(3)], fr.values[0, cls.index(9)]
    assert abs(f3 - 0.5) < 0.03 and abs(f9 - 0.5) < 0.03 and abs(f3 + f9 - 1) < 1e-6
    assert ds.cph_ext_covered_fraction.values[0, 0] == pytest.approx(1.0)
    assert ds.cph_ext_dominant.values[1, 0] == 3 and ds.cph_ext_dominant_share.values[1, 0] == pytest.approx(1.0)
    assert ds.cph_ext_n_classes.values[0, 0] == 2 and ds.cph_ext_n_classes.values[1, 0] == 1
    assert ds.n_pixels.values[2, 0] == 1  # a 150 m link sits in one pixel
    # continuous: cot = column/100 -> length-weighted mean equals the mean column of the samples / 100
    prof = pd.read_parquet(s["profiles_file"])
    p0 = prof[prof.cml_key == "split"]
    assert abs(p0.length_fraction.sum() - 1) < 1e-9
    expect = (p0.col * p0.length_fraction).sum() / 100.0
    assert ds.cot.values[0, 0] == pytest.approx(expect, rel=1e-5)
    # class codes are never averaged: dominant is one of the genuine codes
    assert set(np.unique(ds.cph_ext_dominant.values)) <= {3, 9}


def test_stable_under_sampling_refinement(split_scene, grid, tmp_path):
    lb = _boundary_lon(grid)
    rng = np.random.default_rng(4)
    rows = []
    for i in range(20):
        lo_a, la_a, _ = G.fwd(lb, rng.uniform(-2, 2), rng.uniform(0, 360), rng.uniform(2e3, 15e3))
        lo_b, la_b, _ = G.fwd(lo_a, la_a, rng.uniform(0, 360), rng.uniform(1e3, 30e3))
        rows.append(dict(link_id=f"l{i}", latitude_a=la_a, longitude_a=lo_a, latitude_b=la_b, longitude_b=lo_b))
    cm = pd.DataFrame(rows)
    out = {}
    for spp in (5.0, 20.0, 80.0):
        s = run([split_scene], tmp_path / f"o{spp}", cmls=cm, cfg=engine.ExtractConfig(samples_per_pixel=spp),
                workers=1, log=lambda *a: None)
        out[spp] = xr.load_dataset(s["cmls_file"], mask_and_scale=False).cph_ext_fraction.values
    assert np.max(np.abs(out[20.0] - out[80.0])) < 0.03
    assert np.max(np.abs(out[5.0] - out[80.0])) < 0.11


def test_points_neighbourhood_and_flags(split_scene, grid, tmp_path):
    lb = _boundary_lon(grid)
    pts = pd.DataFrame(dict(site_id=["edge", "far"], latitude=[0.0, 10.0], longitude=[lb - 0.01, -20.0],
                            altitude_m=[np.nan, 100.0], position_uncertain=[1, 0]))
    s = run([split_scene], tmp_path / "p", points=pts, cfg=engine.ExtractConfig(neighbourhood=True), workers=1,
            log=lambda *a: None)
    ds = xr.load_dataset(s["points_file"], mask_and_scale=False)
    nb = ds.cph_ext_nbr.values[0, 0]
    assert set(nb.tolist()) == {3, 9} and ds.nbr_n_classes.values[0, 0] == 2
    assert ds.position_uncertain.values.tolist() == [1, 0]
    assert ds.cph_ext.values[1, 0] == 3 and ds.nbr_same_class_fraction.values[1, 0] == pytest.approx(1.0)


def test_profiles_without_parquet_engine(split_scene, grid, tmp_path, monkeypatch):
    """A missing optional parquet engine must not fail scenes: profiles fall back to gzip CSV."""
    from seviri_cpp_collocate.extraction import run as R
    monkeypatch.setattr(R, "has_parquet", lambda: False)
    lb = _boundary_lon(grid)
    lo_a, la_a, _ = G.fwd(lb, 0.0, 270.0, 5000.0)
    lo_b, la_b, _ = G.fwd(lb, 0.0, 90.0, 5000.0)
    cm = pd.DataFrame(dict(link_id=["a"], latitude_a=[la_a], longitude_a=[lo_a], latitude_b=[la_b], longitude_b=[lo_b]))
    s = run([split_scene], tmp_path / "o", cmls=cm, cfg=engine.ExtractConfig(cml_profile=True), workers=1,
            log=lambda *a: None)
    assert s["failed"] == [] and s["profiles_file"].endswith(".csv.gz")
    prof = R.read_table(s["profiles_file"])
    assert abs(prof.length_fraction.sum() - 1) < 1e-9 and set(prof.cph_ext.unique()) <= {3, 9}
