"""Crops: a TAR of genuine CPP scenes (and a synthetic CTX TAR) is cropped around 172 real sites; the parallax
correction run on the crops must give exactly the values of the run on the full-disk files."""
import hashlib
import os
import shutil
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seviri_cpp_collocate as scc
from seviri_cpp_collocate import crops
from seviri_cpp_collocate.extraction.cth import CTHDirectory

SCENE_DIR = os.environ.get("SCC_SCENE_DIR")
POINTS = Path(__file__).resolve().parents[3] / "METACENTRUM_CPP_BUNDLE" / "inputs_roundall" / "points_roundall.csv"
pytestmark = [pytest.mark.integration, pytest.mark.skipif(not SCENE_DIR, reason="SCC_SCENE_DIR not set")]


def _sites():
    if POINTS.exists():
        return pd.read_csv(POINTS)
    return pd.DataFrame(dict(site_id=["Ljubljana", "Payerne", "Niamey", "Manaus", "Helsinki"],
                             latitude=[46.05, 46.81, 13.5, -3.2, 60.2], longitude=[14.5, 6.94, 2.1, -60.6, 24.9]))


def _ctx(cpp: Path, dest: Path) -> Path:
    """CTX look-alike with a varying cloud-top height field (0-14 km), so the parallax trace matters."""
    p = dest / cpp.name.replace("CPPin", "CTXin")
    shutil.copy2(cpp, p)
    with h5py.File(p, "r+") as h:
        ny, nx = h["cph_ext"].shape[1:]
        yy, xx = np.mgrid[0:ny, 0:nx]
        f = (7000 + 7000 * np.sin(yy / 37.0) * np.cos(xx / 23.0)).astype(np.int16)[None]
        d = h.create_dataset("cth", data=f, chunks=(1, 928, 928), compression="gzip")
        d.attrs["units"] = np.bytes_("m")
        d.attrs["_FillValue"] = np.int16(-1)
    return p


def _tar(path: Path, files):
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for f in files:
            tf.add(f, arcname=f"ORDX/{f.name}")
    return path


def _parts(d: Path):
    return {p.name: p for p in (d / "parts" / "points").glob("*.nc")}


def test_crop_tar_and_parallax_equal(tmp_path):
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:3]
    sites = _sites()
    cdir = tmp_path / "ctx"
    cdir.mkdir()
    ctx = [_ctx(s, cdir) for s in scenes]
    cpp_tar = _tar(tmp_path / "ORDCPP_1.tar", scenes)
    ctx_tar = _tar(tmp_path / "ORDCTX_1.tar", ctx)
    out = tmp_path / "crops"
    m1 = crops.crop_tar(cpp_tar, out / "ORDCPP_1.crop.h5", sites, half=20, workers=2, order="ORDCPP", log=None)
    m2 = crops.crop_tar(ctx_tar, out / "ORDCTX_1.crop.h5", sites, half=20, workers=1, order="ORDCTX", log=None)
    assert len(m1) == 3 and len(m2) == 3 and not crops.verify_crop_file(out / "ORDCPP_1.crop.h5")
    # provenance: SHA-256 of the original files
    want = {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in scenes}
    assert dict(zip(m1.scene, m1.sha256)) == want
    assert (m1.n_vars >= 8).all() and (m2.n_vars == m1.n_vars + 1).all()
    # much smaller than the full files
    assert (out / "ORDCPP_1.crop.h5").stat().st_size < 0.2 * cpp_tar.stat().st_size
    # same correction from full files and from crops
    kw = dict(points=sites, parallax="cth", workers=1, log=lambda *a: None, assemble=False, neighbourhood=True)
    scc.extract([str(s) for s in scenes], tmp_path / "full", cth_source=CTHDirectory(cdir), **kw)
    paths = crops.crop_scene_paths([out / "ORDCPP_1.crop.h5"])
    assert [Path(p).name for p in paths] == [s.name for s in scenes]
    scc.extract(paths, tmp_path / "crop", cth_source=crops.CropCTH([out / "ORDCTX_1.crop.h5"]), **kw)
    a, b = _parts(tmp_path / "full"), _parts(tmp_path / "crop")
    assert sorted(a) == sorted(b) and len(a) == 3
    n_corr = 0
    for k in a:
        with xr.open_dataset(a[k]) as da, xr.open_dataset(b[k]) as db:
            assert set(da.data_vars) == set(db.data_vars)
            for v in da.data_vars:
                x, y = da[v].values, db[v].values
                same = np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
                assert same, (k, v)
            if "parallax_status" in da:
                n_corr += int((da.parallax_status.values == 1).sum())
    assert n_corr > 0   # the trace was really used
    # a crop scene refuses full-disk reads and reports pixels outside every window as missing
    from seviri_cpp_collocate.satellite.product_reader import open_scene
    with open_scene(paths[0]) as s:
        with pytest.raises(NotImplementedError):
            s.read_full("cph_ext")
        v, ok = s.read_pixels(["cot"], [0], [0])["cot"]
        assert not ok[0] and np.isnan(v[0]) and s.n_uncovered == 1
