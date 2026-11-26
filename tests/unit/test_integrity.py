import hashlib
import io
import tarfile

import numpy as np
import pytest

from seviri_cpp_collocate.cmsaf.download import extract_members_from_tar, tarfile_member_bytes
from seviri_cpp_collocate.cmsaf.integrity import md5_file, read_md5_list, verify_hdf5_chunks, verify_member_file
from seviri_cpp_collocate.cmsaf.sources import ByteSource, local_source, url_without_userinfo
from seviri_cpp_collocate.cmsaf.tar_index import (TarFormatError, parse_scene_name, verify_member_header, walk_tar)
from seviri_cpp_collocate.satellite.cloud_classes import ClassCodeError, check_cph_ext_attrs
from seviri_cpp_collocate.satellite.product_reader import Scene, classify_variable, decode
from tests.conftest import write_scene


@pytest.fixture(scope="module")
def tar_with_scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("tar")
    a = write_scene(d / "CPPin20220112120000405SVMSGI1MD.nc")
    b = write_scene(d / "CPPin20220112121500405SVMSGI1MD.nc", time="2022-01-12T12:15:00")
    t = d / "ORDTEST_01.tar"
    with tarfile.open(t, "w", format=tarfile.GNU_FORMAT) as tf:
        tf.add(a, arcname=a.name)
        tf.add(b, arcname="some/long/" + "x" * 120 + "/" + b.name)  # GNU long name
        info = tarfile.TarInfo("README.txt")
        data = b"hello"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return t, a, b


def test_walk_tar_offsets_equal_tarfile(tar_with_scenes):
    t, a, b = tar_with_scenes
    src = local_source(t)
    members = list(walk_tar(src))
    assert [m.basename for m in members] == [a.name, b.name, "README.txt"]
    for m in members:
        raw = src.read_range(m.data_offset, m.data_offset + m.size - 1)
        assert raw == tarfile_member_bytes(t, m.name)  # range bytes == conventional extraction
        verify_member_header(src, m)
    assert members[0].size == a.stat().st_size


def test_extract_members_and_verify(tar_with_scenes, tmp_path):
    t, a, b = tar_with_scenes
    out = extract_members_from_tar(t, tmp_path)
    assert sorted(p.name for p in out) == sorted([a.name, b.name])  # only .nc, base names only
    for p in out:
        src = a if p.name == a.name else b
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashlib.sha256(src.read_bytes()).hexdigest()


def test_corrupted_header_and_truncation(tar_with_scenes, tmp_path):
    t, *_ = tar_with_scenes
    data = bytearray(t.read_bytes())
    bad = tmp_path / "bad.tar"
    data2 = bytearray(data)
    data2[10] ^= 0xFF  # corrupt the first header name
    bad.write_bytes(bytes(data2))
    with pytest.raises(TarFormatError, match="checksum"):
        list(walk_tar(local_source(bad)))
    trunc = tmp_path / "trunc.tar"
    first = list(walk_tar(local_source(t)))[0]
    trunc.write_bytes(bytes(data[: first.data_offset + first.size + 600]))
    with pytest.raises(TarFormatError):
        list(walk_tar(local_source(trunc)))


def test_member_verification_detects_flipped_compressed_byte(tar_with_scenes, tmp_path):
    _, a, _ = tar_with_scenes
    rep = verify_member_file(a, a.stat().st_size)
    assert rep["n_chunks"] == 8 * 4  # 8 gridded variables x 4 chunks
    import h5py
    with h5py.File(a, "r") as h:
        info = h["cot"].id.get_chunk_info(0)
    data = bytearray(a.read_bytes())
    data[info.byte_offset + info.size // 2] ^= 0x55
    p = tmp_path / "flip.nc"
    p.write_bytes(bytes(data))
    with pytest.raises(Exception):
        verify_member_file(p, len(data))
    with pytest.raises(ValueError, match="size"):
        verify_member_file(a, a.stat().st_size + 1)


def test_md5_and_lists(tar_with_scenes, tmp_path):
    t, *_ = tar_with_scenes
    assert md5_file(t) == hashlib.md5(t.read_bytes()).hexdigest()
    f = tmp_path / "md5.txt"
    f.write_text(f"{md5_file(t)}  {t.name}\nnot a line\n")
    assert read_md5_list(f) == {t.name: md5_file(t)}


def test_byte_source_window_and_url_redaction(tar_with_scenes):
    t, a, _ = tar_with_scenes
    src = local_source(t)
    m = next(walk_tar(src))
    w = src.window(m.data_offset, m.size)
    with Scene(w, name=m.basename) as s:  # h5py reads the member straight out of the TAR
        v, ok = s.read_pixels(["cph_ext"], np.array([1856]), np.array([1856]))["cph_ext"]
        assert v[0] == 3 and ok[0]
    assert verify_hdf5_chunks(src.window(m.data_offset, m.size))["n_chunks"] > 0
    assert url_without_userinfo("https://u:p@cmsaf.dwd.de/data/ORD1/x.tar?token=1") == "https://cmsaf.dwd.de/data/ORD1/x.tar"
    with pytest.raises(IOError):
        ByteSource(lambda lo, hi: b"x", 100, block=10).read(20)


def test_scene_names():
    p = parse_scene_name("CPPin20220112120000405SVMSGI1MD.nc")
    assert p["product"] == "CPP" and p["nominal_time"] == "2022-01-12T12:00:00" and p["version"] == "405"
    assert parse_scene_name("readme.txt") is None


def test_decoding_fill_scale_and_classes(scene_const):
    with Scene(scene_const) as s:
        assert s.variables["cph_ext"].kind == "categorical"
        assert s.variables["processing_flag"].kind == "bitfield"
        r = np.array([1856, 0, 1856])
        c = np.array([1856, 0, 1857])
        vals = s.read_pixels(["cph_ext", "cot", "processing_flag"], r, c)
        ce, ok = vals["cph_ext"]
        assert list(ce) == [3, -1, 3] and list(ok) == [True, False, True]
        cot, okc = vals["cot"]
        assert abs(cot[0] - 12.34) < 1e-9 and np.isnan(cot[1]) and not okc[1]
        assert vals["processing_flag"][0][0] == 33
        # bbox and direct full-array reads agree
        full = s.read_full("cph_ext")
        rr = np.random.default_rng(0).integers(0, 3712, 500)
        cc = np.random.default_rng(1).integers(0, 3712, 500)
        v, _ = s.read_pixels(["cph_ext"], rr, cc)["cph_ext"]
        assert np.array_equal(v, full[rr, cc])


def test_fill_never_becomes_valid():
    info = classify_variable("cot", np.int16, dict(_FillValue=np.int16(-1), scale_factor=0.01, add_offset=5.0,
                                                   valid_range=np.array([0, 100], np.int16)))
    v, ok = decode(info, np.array([-1, 0, 100, 101], np.int16))
    assert np.isnan(v[0]) and v[1] == 5.0 and v[2] == 6.0 and np.isnan(v[3])
    assert list(ok) == [False, True, True, False]
    ci = classify_variable("cph_ext", np.int16, dict(_FillValue=np.int16(-1), flag_values=np.arange(10),
                                                     flag_meanings=" ".join(["m"] * 10), valid_range=np.array([0, 9])))
    v, ok = decode(ci, np.array([-1, 9, 12], np.int16))
    assert list(v) == [-1, 9, -1] and list(ok) == [False, True, False]


def test_cph_ext_code_table_is_enforced():
    good = dict(flag_values=np.arange(10), _FillValue=-1,
                flag_meanings="clear not_used not_used water supercooled not_used opaque_ice cirrus overlap overshooting_convection")
    assert check_cph_ext_attrs(good)[9] == "overshooting_convection"
    bad = dict(good, flag_meanings=good["flag_meanings"].replace("cirrus", "ice"))
    with pytest.raises(ClassCodeError):
        check_cph_ext_attrs(bad)


def test_missing_cph_ext_is_reported_not_substituted(tmp_path):
    import netCDF4
    from seviri_cpp_collocate.satellite.cloud_classes import MissingVariableError
    p = write_scene(tmp_path / "CPPin20220112120000405SVMSGI1MD.nc")
    d = netCDF4.Dataset(p, "a")
    d.renameVariable("cph_ext", "cph_ext_removed")
    d.close()
    with Scene(p) as s, pytest.raises(MissingVariableError, match="cph_ext"):
        s.read_pixels(["cph_ext"], np.array([1856]), np.array([1856]))
