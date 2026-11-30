"""Final-output assembly: parallel part concatenation equals xr.concat; finals are never removed by a failed write;
assemble=False leaves finals untouched."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seviri_cpp_collocate as scc
from seviri_cpp_collocate.extraction import run as R
from tests.conftest import write_scene

PTS = pd.DataFrame(dict(site_id=["a", "b", "c"], latitude=[50.0, 0.0, -20.0], longitude=[10.0, 0.0, 25.0]))
CML = pd.DataFrame(dict(link_id=["x", "y"], latitude_a=[50.0, -20.0], longitude_a=[10.0, 25.0],
                        latitude_b=[50.05, -20.1], longitude_b=[10.1, 25.05]))
TIMES = ("2022-01-12T12:00:00", "2022-01-12T12:15:00", "2022-01-12T12:30:00", "2022-01-12T12:45:00")


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("four")
    out = []
    for i, t in enumerate(TIMES):
        p = d / f"CPPin{t.replace('-', '').replace(':', '').replace('T', '')}405SVMSGI1MD.nc"
        write_scene(p, time=t, cph_ext=np.full((3712, 3712), [3, 6, 9, 4][i], np.int16))
        out.append(p)
    return out


def _same(a: xr.Dataset, b: xr.Dataset):
    assert set(a.variables) == set(b.variables)
    assert dict(a.sizes) == dict(b.sizes)
    for v in a.variables:
        assert a[v].dims == b[v].dims, v
        x, y = a[v].values, b[v].values
        if x.dtype.kind in "fc":
            np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
            np.testing.assert_array_equal(np.nan_to_num(x), np.nan_to_num(y))
        else:
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("kind", ["points", "cmls"])
@pytest.mark.parametrize("workers", [1, 2])
def test_concat_parts_equals_xr_concat(scenes, tmp_path, kind, workers):
    out = tmp_path / "o"
    scc.extract(scenes, out, points=PTS, cmls=CML, neighbourhood=True, workers=1, log=lambda *a: None)
    parts = sorted((out / "parts" / kind).glob("*.nc"))
    assert len(parts) == len(TIMES)
    ref = xr.concat([R.load_part(p) for p in parts], dim="time", data_vars="minimal", coords="minimal",
                    compat="override", join="override")
    got = R.concat_parts(parts, workers=workers)
    _same(ref, got)
    # the assembled final (written via concat_parts + verified write) equals the reference too
    _same(R.load_part(out / f"{kind}.nc").drop_attrs(), ref.drop_attrs())


def test_failed_write_keeps_existing_final(scenes, tmp_path, monkeypatch):
    out = tmp_path / "o"
    scc.extract(scenes, out, points=PTS, workers=1, log=lambda *a: None)
    final = out / "points.nc"
    before = final.read_bytes()
    monkeypatch.setattr(R, "_verify_nc", lambda *a, **k: (_ for _ in ()).throw(IOError("verification failed")))
    with pytest.raises(IOError):
        R._write(R.load_part(final), final, verify=True)
    assert final.read_bytes() == before
    assert not list(out.glob("*.tmp.nc"))


def test_verify_detects_wrong_time_length(scenes, tmp_path):
    out = tmp_path / "o"
    scc.extract(scenes[:2], out, points=PTS, workers=1, log=lambda *a: None)
    R._verify_nc(out / "points.nc", 2)
    with pytest.raises(IOError):
        R._verify_nc(out / "points.nc", 3)


def test_assemble_false_leaves_finals(scenes, tmp_path):
    out = tmp_path / "o"
    scc.extract(scenes[:2], out, points=PTS, workers=1, log=lambda *a: None)
    final = out / "points.nc"
    before = final.read_bytes()
    s = scc.extract(scenes[2:], out, points=PTS, workers=1, log=lambda *a: None, assemble=False)
    assert s["assembled"] is False and final.read_bytes() == before
    assert len(list((out / "parts" / "points").glob("*.nc"))) == 4
