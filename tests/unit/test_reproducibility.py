import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seviri_cpp_collocate as scc
from seviri_cpp_collocate.cli import main
from tests.conftest import write_scene

PTS = pd.DataFrame(dict(site_id=["a", "b", "c"], latitude=[50.0, 0.0, -20.0], longitude=[10.0, 0.0, 25.0],
                        altitude_m=[300.0, np.nan, 1200.0]))
CML = pd.DataFrame(dict(link_id=["x", "y"], latitude_a=[50.0, -20.0], longitude_a=[10.0, 25.0],
                        latitude_b=[50.05, -20.1], longitude_b=[10.1, 25.05]))


@pytest.fixture(scope="module")
def three_scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("three")
    for i, t in enumerate(("2022-01-12T12:00:00", "2022-01-12T12:15:00", "2022-01-12T12:30:00")):
        ce = np.full((3712, 3712), [3, 6, 9][i], np.int16)
        write_scene(d / f"CPPin{t.replace('-', '').replace(':', '').replace('T', '')}405SVMSGI1MD.nc", time=t, cph_ext=ce)
    return d


def _vals(path):
    ds = xr.load_dataset(path, mask_and_scale=False)
    return {v: ds[v].values for v in ds.data_vars if ds[v].dtype.kind in "fiuM"}, ds


def test_identical_output_for_identical_input(three_scenes, tmp_path):
    a = scc.extract(three_scenes, tmp_path / "a", points=PTS, cmls=CML, workers=1, log=lambda *a: None)
    b = scc.extract(three_scenes, tmp_path / "b", points=PTS, cmls=CML, workers=2, log=lambda *a: None)
    for k in ("points_file", "cmls_file"):
        va, da = _vals(a[k])
        vb, db = _vals(b[k])
        assert list(da.time.values) == sorted(da.time.values)
        for v in va:
            assert np.array_equal(va[v], vb[v], equal_nan=True), v
        assert list(da.source_file.values) == list(db.source_file.values)
    _, d = _vals(a["points_file"])
    assert d.cph_ext.values[0].tolist() == [3, 6, 9]  # each step traceable to its own scene
    assert "CM SAF" in d.attrs["source_attribution"] and d.attrs["software_version"]


def test_resume_after_interruption(three_scenes, tmp_path):
    first = tmp_path / "subset"
    first.mkdir()
    for p in sorted(three_scenes.glob("*.nc"))[:2]:
        shutil.copy(p, first / p.name)
    out = tmp_path / "out"
    s1 = scc.extract(first, out, points=PTS, workers=1, log=lambda *a: None)
    assert s1["n_processed"] == 2
    s2 = scc.extract(three_scenes, out, points=PTS, workers=1, log=lambda *a: None)
    assert s2["n_resumed"] == 2 and s2["n_processed"] == 1
    full = scc.extract(three_scenes, tmp_path / "fresh", points=PTS, workers=1, log=lambda *a: None)
    va, _ = _vals(s2["points_file"])
    vb, _ = _vals(full["points_file"])
    for v in va:
        assert np.array_equal(va[v], vb[v], equal_nan=True), v
    # a changed configuration does not reuse parts made with another one
    s3 = scc.extract(three_scenes, out, points=PTS, workers=1, neighbourhood=True, log=lambda *a: None)
    assert s3["n_resumed"] == 0


def test_cli_extract_inspect_validate_plot(three_scenes, tmp_path, capsys):
    p = tmp_path / "pts.csv"
    PTS.to_csv(p, index=False)
    c = tmp_path / "cml.csv"
    CML.to_csv(c, index=False)
    assert main(["extract", str(three_scenes), str(tmp_path / "cli"), "--points", str(p), "--cmls", str(c),
                 "--workers", "1", "--parallax", "sensitivity", "--neighbourhood"]) == 0
    ds = xr.load_dataset(tmp_path / "cli" / "points.nc")
    assert "cph_ext_sens" in ds and ds.sizes["time"] == 3
    scene = sorted(three_scenes.glob("*.nc"))[0]
    assert main(["inspect", str(scene)]) == 0
    assert '"has_cph_ext": true' in capsys.readouterr().out
    assert main(["validate", str(scene)]) == 0
    assert '"roundtrip_pixel_mismatches": 0' in capsys.readouterr().out
    png = tmp_path / "m.png"
    assert main(["plot", str(tmp_path / "cli" / "points.nc"), str(png), "--scene", str(scene)]) == 0
    assert png.stat().st_size > 10000
    png2 = tmp_path / "c.png"
    assert main(["plot", str(tmp_path / "cli" / "cmls.nc"), str(png2), "--scene", str(scene)]) == 0
    assert main(["--version"]) == 0


def test_download_refuses_without_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("CMSAF_USER", raising=False)
    monkeypatch.delenv("CMSAF_PASSWORD", raising=False)
    monkeypatch.delenv("CMSAF_ORDER_USER", raising=False)
    monkeypatch.delenv("CMSAF_ORDER_PASSWORD", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "none"))
    with pytest.raises(PermissionError, match="credentials"):
        scc.download("ORD1", tmp_path)


def test_to_table_keeps_integer_codes(three_scenes, tmp_path):
    s = scc.extract(three_scenes, tmp_path / "t", points=PTS, cmls=CML, workers=1, log=lambda *a: None)
    tp = scc.to_table(s["points_file"])
    assert len(tp) == 3 * 3 and tp.cph_ext.dtype.kind == "i"
    assert sorted(tp.cph_ext.unique().tolist()) == [3, 6, 9]
    assert {"observation_time", "interval_start", "scan_offset_s", "source_file"} <= set(tp.columns)
    tc = scc.to_table(s["cmls_file"])
    assert len(tc) == 2 * 3 and tc.cph_ext_dominant.dtype.kind == "i"
    assert (tc.cph_ext_fraction_3 + tc.cph_ext_fraction_6 + tc.cph_ext_fraction_9 - tc.cph_ext_covered_fraction).abs().max() < 1e-6
