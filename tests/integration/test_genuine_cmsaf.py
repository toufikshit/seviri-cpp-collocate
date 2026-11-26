"""Integration tests on genuine CM SAF files (skipped unless the environment points at them).

SCC_SCENE_DIR : folder with genuine CLAAS-3 CPP scenes (CPPin*.nc)
SCC_AUX_FILE  : CM SAF CLAAS-3 aux file claas3_level2_aux_data.nc
SCC_TAR_FILE  : a whole order TAR whose members also exist (range-retrieved) in SCC_SCENE_DIR
SCC_ORDER     : a live order id (network tests; credentials from env/netrc)
"""
import os
from pathlib import Path

import numpy as np
import pytest

from seviri_cpp_collocate.satellite.cloud_classes import CPH_EXT_EXPECTED, CPH_EXT_TO_CPH
from seviri_cpp_collocate.satellite.product_reader import Scene

SCENES = sorted(Path(os.environ["SCC_SCENE_DIR"]).glob("CPPin*.nc")) if os.environ.get("SCC_SCENE_DIR") else []
AUX = os.environ.get("SCC_AUX_FILE")
TAR = os.environ.get("SCC_TAR_FILE")
ORDER = os.environ.get("SCC_ORDER")
pytestmark = pytest.mark.integration
need_scenes = pytest.mark.skipif(not SCENES, reason="SCC_SCENE_DIR not set")


@need_scenes
@pytest.mark.parametrize("path", SCENES, ids=[p.name[5:17] for p in SCENES])
def test_cph_ext_audit(path):
    with Scene(path) as s:
        assert s.variables["cph_ext"].flags == CPH_EXT_EXPECTED
        ce = s.read_full("cph_ext")
        cp = s.read_full("cph")
        assert set(np.unique(ce).tolist()) <= {-1, 0, 3, 4, 6, 7, 8, 9}
        for a, b in CPH_EXT_TO_CPH.items():
            assert np.all(cp[ce == a] == b)
        assert np.array_equal(ce == -1, cp == -1)
        assert s.grid.signature  # navigation read from the file
        assert str(s.nominal_time).replace("-", "").replace(":", "").replace("T", "")[:12] == path.name[5:17]


@need_scenes
def test_values_equal_independent_netcdf4_reads():
    import netCDF4
    rng = np.random.default_rng(0)
    r = rng.integers(0, 3712, 3000)
    c = rng.integers(0, 3712, 3000)
    path = SCENES[0]
    d = netCDF4.Dataset(path)
    with Scene(path) as s:
        names = [v for v in s.variables if v in d.variables]
        vals = s.read_pixels(names, r, c)
        for v in names:
            ref = d.variables[v][0][r, c]  # netCDF4 applies mask/scale/offset itself
            mine, ok = vals[v]
            refm = np.ma.getmaskarray(ref)
            assert np.array_equal(~ok, refm), v
            if s.variables[v].kind == "continuous":
                assert np.allclose(mine[ok], np.ma.filled(ref, np.nan)[ok], rtol=1e-6, atol=0), v
            else:
                assert np.array_equal(mine[ok], np.ma.filled(ref, -1)[ok].astype(mine.dtype)), v
    d.close()


@pytest.mark.skipif(not (SCENES and AUX), reason="needs SCC_SCENE_DIR and SCC_AUX_FILE")
def test_geolocation_against_official_aux():
    from seviri_cpp_collocate.api import validate
    rep = validate(SCENES[0], AUX, n_random=4000)
    assert rep["aux_offdisk_mask_agreement"] == 1.0
    assert rep["aux_geolocation_max_m"] < 1.0
    assert rep["roundtrip_pixel_mismatches"] == 0
    assert rep["proj_max_abs_angle_diff_rad"] < 1e-12


@pytest.mark.skipif(not (SCENES and AUX), reason="needs SCC_SCENE_DIR and SCC_AUX_FILE")
def test_scan_table_equals_aux_acq_time():
    import h5py
    from seviri_cpp_collocate.satellite.scan_time import scan_offset_seconds
    rng = np.random.default_rng(1)
    rows = np.sort(rng.integers(0, 3712, 300))
    with h5py.File(AUX, "r") as a, Scene(SCENES[0]) as s:
        g = int(s.scalars["georef_offset_corrected"])
        ref = np.array([a["acq_time"][g, r, 1856] for r in rows])
    ref = np.where(ref == -9999, np.nan, ref)
    mine = scan_offset_seconds(rows)
    ok = np.isfinite(ref)
    assert np.allclose(mine[ok], ref[ok], atol=1e-3)


@pytest.mark.skipif(not (TAR and SCENES), reason="needs SCC_TAR_FILE")
def test_range_retrieved_members_equal_conventional_tar_extraction():
    import hashlib
    import tarfile
    names = {p.name: p for p in SCENES}
    n = 0
    with tarfile.open(TAR, "r:") as t:
        for m in t.getmembers():
            base = m.name.rsplit("/", 1)[-1]
            if base in names:
                a = hashlib.sha256(t.extractfile(m).read()).hexdigest()
                b = hashlib.sha256(names[base].read_bytes()).hexdigest()
                assert a == b, base
                n += 1
    assert n >= 1


@pytest.mark.network
@pytest.mark.skipif(not (ORDER and SCENES), reason="needs SCC_ORDER and network")
def test_remote_streaming_equals_local():
    """Pixels read straight from the remote TAR over HTTP ranges (prefix inflation) equal the local file."""
    import pandas as pd
    from urllib.parse import urljoin
    from seviri_cpp_collocate.cmsaf import auth, orders
    from seviri_cpp_collocate.cmsaf.sources import http_source
    inv = Path(os.environ.get("SCC_INVENTORY_DIR", ""))
    tars, mem = orders.load_inventory(inv, ORDER)
    local = SCENES[0]
    row = mem[mem.member.str.endswith(local.name)].iloc[0]
    s = auth.make_session()
    src = http_source(urljoin(orders.order_url(ORDER), row.tar), s)
    win = src.window(int(row.data_offset), int(row.size_bytes))
    rng = np.random.default_rng(2)
    r = rng.integers(1900, 2400, 200)
    c = rng.integers(1900, 2400, 200)
    with Scene(win, name=local.name) as rem, Scene(local) as loc:
        a = rem.read_pixels(["cph_ext", "cot"], r, c, method="prefix")
        b = loc.read_pixels(["cph_ext", "cot"], r, c)
    assert np.array_equal(a["cph_ext"][0], b["cph_ext"][0])
    assert np.array_equal(a["cot"][0], b["cot"][0], equal_nan=True)
    assert win.bytes_read < int(row.size_bytes) * 0.6
    _ = pd
