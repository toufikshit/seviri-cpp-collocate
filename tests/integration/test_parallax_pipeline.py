"""End-to-end test of parallax_pipeline on genuine CPP scenes with synthetic CTX files (CTX is a separate order).

Two CPP scenes are packed in one TAR, the CTX TAR holds a uniform 10 km cloud-top deck for the first scene only.
Checks: pairing by nominal time, the scene without CTX is recorded (not extracted) once the CTX order is complete,
the corrected pixel moves by about 10 km x tan(VZA), the uncorrected class equals the native-pixel class of a
plain ``parallax='none'`` run, raw TARs are kept, and a re-run does nothing.
"""
import os
import shutil
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import seviri_cpp_collocate as scc
from seviri_cpp_collocate import parallax_pipeline as pp
from seviri_cpp_collocate.cmsaf.download import append_manifest

SCENE_DIR = os.environ.get("SCC_SCENE_DIR")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(not SCENE_DIR, reason="SCC_SCENE_DIR not set")]
SITES = pd.DataFrame(dict(site_id=["Ljubljana", "Payerne", "Niamey", "Manaus"], latitude=[46.05, 46.81, 13.5, -3.2],
                          longitude=[14.5, 6.94, 2.1, -60.6]))


def _fake_ctx(cpp: Path, dest: Path, value: float) -> Path:
    p = dest / cpp.name.replace("CPPin", "CTXin")
    shutil.copy2(cpp, p)
    with h5py.File(p, "r+") as h:
        shape = h["cph_ext"].shape
        d = h.create_dataset("cth", data=np.full(shape, value, np.float32), chunks=(1, 928, 928), compression="gzip")
        d.attrs["units"] = np.bytes_("m")
        d.attrs["_FillValue"] = np.float32(-1.0)
    return p


def _tar(order_dir: Path, name: str, files):
    order_dir.mkdir(parents=True, exist_ok=True)
    t = order_dir / name
    with tarfile.open(t, "w", format=tarfile.USTAR_FORMAT) as tf:
        for f in files:
            tf.add(f, arcname=f"{order_dir.name}/{f.name}")
    append_manifest(order_dir, [dict(file=name, kind="tar", tar=name, size_bytes=t.stat().st_size, status="ok")])
    pd.DataFrame([dict(tar=name, size_bytes=t.stat().st_size)]).to_csv(order_dir / "tars.csv", index=False)


def test_pipeline(tmp_path):
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:2]
    assert len(scenes) == 2
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(scenes[0], cdir, 10000.0)])
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s["scenes_processed"] == 1 and s["processed_tars_total"] == 1
    miss = pd.read_csv(res / "missing_ctx.csv")
    assert list(miss.basename) == [scenes[1].name]
    assert (raw / "ORDCPP" / "ORDCPP_1.tar").exists() and (raw / "ORDCTX" / "ORDCTX_1.tar").exists()
    r = pp.assemble(SITES, res, workers=1, log=None)
    assert r["n_scenes"] == 1
    df = pp.table(r["points_file"])
    # rows filter vs keep_all flag: one rain step at Niamey
    one = pd.DataFrame(dict(site_id=["Niamey"], slot_utc=[df.slot_utc.iloc[0]]))
    assert len(pp.table(r["points_file"], rows=one)) == 1
    flagged = pp.table(r["points_file"], rows=one, keep_all=True)
    assert len(flagged) == len(df) and flagged.in_rows.sum() == 1
    assert flagged.loc[flagged.in_rows, "site_id"].tolist() == ["Niamey"]
    # uniform 10 km deck: every site is corrected, shift ~ 10 km x tan(VZA)
    assert (df.parallax_status == 1).all(), df
    rule = 10.0 * np.tan(np.radians(df.vza.astype(float)))
    assert np.allclose(df.parallax_shift_km, rule, rtol=0.25, atol=3.5), df[["site_id", "parallax_shift_km", "vza"]]
    # uncorrected class == plain native run
    nat = scc.extract([str(scenes[0])], tmp_path / "native", points=SITES, workers=1, log=lambda *a: None)
    import xarray as xr
    with xr.open_dataset(tmp_path / "native" / "points.nc", mask_and_scale=False) as d:
        native = dict(zip(d.site_id.values, d.cph_ext.values[:, 0]))
    assert all(int(native[k]) == int(v) for k, v in zip(df.site_id, df.cph_ext_native)), (native, df)
    # re-run: nothing to do, raw kept
    s2 = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s2["scenes_processed"] == 0 and s2["processed_tars_total"] == 1
    assert not any((tmp_path / "scratch" / "cpp_parallax").iterdir())


def test_waits_for_ctx_order(tmp_path):
    """Without a complete CTX order covering the day, the CPP TAR waits (not processed, not recorded)."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:1]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s["scenes_processed"] == 0 and s["waiting_for_ctx"] == ["ORDCPP/ORDCPP_1.tar"]
    # the server lists the CTX order folder before its TARs are there: still not complete
    (raw / "ORDCTX").mkdir()
    pd.DataFrame(columns=["tar", "size_bytes"]).to_csv(raw / "ORDCTX" / "tars.csv", index=False)
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s["scenes_processed"] == 0 and s["waiting_for_ctx"] == ["ORDCPP/ORDCPP_1.tar"]
    assert not (res / "missing_ctx.csv").exists()


def test_held_cpp_with_ordered_ctx(tmp_path, monkeypatch):
    """CPP we already hold (a TAR copied from Drive) is registered with add_held_tars, paired with an ordered CTX
    order and processed; the held order is never asked from the server."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:1]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    held = raw / "HELD_DRIVE"
    held.mkdir(parents=True)
    with tarfile.open(held / "ORD64749_016.tar", "w", format=tarfile.USTAR_FORMAT) as tf:
        tf.add(scenes[0], arcname=f"ORD64749/{scenes[0].name}")
    with pytest.raises(ValueError):
        pp.add_held_tars(raw, "ORD1", ["x.tar"], log=None)
    mem = pp.add_held_tars(raw, "HELD_DRIVE", [held / "ORD64749_016.tar"], log=None)
    assert list(mem.basename) == [scenes[0].name]
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(scenes[0], cdir, 10000.0)])
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="HELD_DRIVE", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    asked = []

    def list_order(order, session=None):
        asked.append(order)
        t = raw / order / f"{order}_1.tar"
        return pd.DataFrame([dict(tar=t.name, size_bytes=t.stat().st_size)])
    monkeypatch.setattr(pp._orders, "list_order", list_order)
    lst = pp.listing(pp.read_orders(orders), raw, None, lambda *a: None)
    assert asked == ["ORDCTX"] and set(lst.order) == {"ORDCTX"}
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s["scenes_processed"] == 1 and s["processed_tars_total"] == 1, s


def test_held_tar_with_days_without_ctx_order(tmp_path):
    """A held TAR also holds a day no CTX order covers: it does not wait for it. The scene of the covered day is
    processed, the other one goes to missing_ctx.csv. A CM SAF CPP order in the same state still waits."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))
    a = scenes[0]
    b = next(s for s in scenes if s.name[5:13] != a.name[5:13])
    day = pd.Timestamp(a.name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    held = raw / "HELD_DRIVE"
    held.mkdir(parents=True)
    with tarfile.open(held / "CPP_2day.tar", "w", format=tarfile.USTAR_FORMAT) as tf:
        for s in (a, b):
            tf.add(s, arcname=s.name)
    pp.add_held_tars(raw, "HELD_DRIVE", [held / "CPP_2day.tar"], log=None)
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", [a, b])
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(a, cdir, 10000.0)])
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="HELD_DRIVE", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert s["scenes_processed"] == 1 and s["waiting_for_ctx"] == ["ORDCPP/ORDCPP_1.tar"], s
    miss = pd.read_csv(res / "missing_ctx.csv")
    assert list(miss.basename) == [b.name] and list(miss.tar) == ["CPP_2day.tar"]


def test_ctx_arriving_later_is_processed(tmp_path, monkeypatch):
    """A CPP TAR processed while part of its CTX was missing: when that CTX arrives (a second CTX TAR of the order),
    the missing scene alone is processed, listed in resolved_ctx.csv, and not processed again. The second run uses
    another package version (new part digest): assemble still joins both scenes."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:2]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(scenes[0], cdir, 10000.0)])
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    kw = dict(scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    s = pp.run(orders, SITES, raw, res, **kw)
    assert s["scenes_processed"] == 1
    t1 = pd.read_csv(raw / "ORDCTX" / "tars.csv")
    _tar(raw / "ORDCTX", "ORDCTX_2.tar", [_fake_ctx(scenes[1], cdir, 10000.0)])
    pd.concat([t1, pd.read_csv(raw / "ORDCTX" / "tars.csv")]).to_csv(raw / "ORDCTX" / "tars.csv", index=False)
    import seviri_cpp_collocate.extraction.run as xr_run
    monkeypatch.setattr(xr_run, "__version__", "9.9.9")
    s = pp.run(orders, SITES, raw, res, **kw)
    man = pd.read_csv(res / "parallax_cth" / "parts" / "manifest.csv")
    assert man.digest.nunique() == 2
    assert s["scenes_processed"] == 1 and s["processed_tars_total"] == 1, s
    assert list(pd.read_csv(res / "resolved_ctx.csv").basename) == [scenes[1].name]
    s = pp.run(orders, SITES, raw, res, **kw)
    assert s["scenes_processed"] == 0
    assert pp.assemble(SITES, res, workers=1, log=None)["n_scenes"] == 2


def test_new_orders_while_running(tmp_path, monkeypatch):
    """wait_for_orders: the CTX order is not on the server at the first listing and appears later; the same run
    downloads it and then processes the CPP TAR (no second run needed)."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:1]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    server = tmp_path / "server"
    _tar(server / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(server / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(scenes[0], cdir, 10000.0)])
    calls = {"n": 0}

    def list_order(order, session=None):
        calls["n"] += 1
        if order == "ORDCTX" and calls["n"] < 5:          # not ready at the first listing
            raise IOError("HTTP 404")
        t = server / order / f"{order}_1.tar"
        return pd.DataFrame([dict(tar=t.name, size_bytes=t.stat().st_size)])

    def download_tar(session, url, dest, workers=8, verify_members=True):
        order, name = url.rstrip("/").split("/")[-2:]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(server / order / name, dest / name)
        size = (dest / name).stat().st_size
        append_manifest(dest, [dict(file=name, kind="tar", tar=name, size_bytes=size, status="ok")])
        return dict(status="ok", size_bytes=size, md5="x")

    monkeypatch.setattr(pp._orders, "list_order", list_order)
    monkeypatch.setattr(pp._orders, "order_url", lambda o: f"https://example.invalid/data/{o}/")
    monkeypatch.setattr(pp, "download_tar", download_tar)
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    raw, res = tmp_path / "raw", tmp_path / "results"
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", session=object(), workers=1,
               wait_for_orders=True, relist_minutes=0.01, max_wait_hours=0.05, log=None)
    assert s["downloaded"] == 2 and s["scenes_processed"] == 1 and s["processed_tars_total"] == 1, s
    assert (raw / "ORDCTX" / "ORDCTX_1.tar").exists() and (raw / "ORDCPP" / "ORDCPP_1.tar").exists()


def test_process_only_follows_downloads(tmp_path):
    """download=False + wait_for_orders: processing runs as its own process and picks up a CTX order that another
    process downloads later (here: copied in by a thread after a few seconds)."""
    import threading
    import time
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:2]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res = tmp_path / "raw", tmp_path / "results"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    staged = tmp_path / "staged"
    _tar(staged / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(s, cdir, 9000.0) for s in scenes])

    def arrive():
        time.sleep(3)
        shutil.copytree(staged / "ORDCTX", raw / "ORDCTX")
    threading.Thread(target=arrive, daemon=True).start()
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=2,
               wait_for_orders=True, relist_minutes=0.02, max_wait_hours=0.05, log=None)
    assert s["scenes_processed"] == 2 and s["processed_tars_total"] == 1 and not s["waiting_for_ctx"], s


def test_orders_added_to_file_while_running(tmp_path):
    """The order file is read again when it changes: a second CPP+CTX order pair appended (and its TARs copied in)
    while a process-only run is going is processed by the same run."""
    import threading
    import time
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:2]
    days = [pd.Timestamp(s.name[5:13]).strftime("%Y-%m-%d") for s in scenes]
    raw, res = tmp_path / "raw", tmp_path / "results"
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes[:1])
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(scenes[0], cdir, 9000.0)])
    staged = tmp_path / "staged"
    _tar(staged / "ORDCPP2", "ORDCPP2_1.tar", scenes[1:])
    cdir2 = tmp_path / "ctxsrc2"
    cdir2.mkdir()
    _tar(staged / "ORDCTX2", "ORDCTX2_1.tar", [_fake_ctx(scenes[1], cdir2, 9000.0)])
    orders = tmp_path / "orders.csv"
    rows = [dict(order_id="ORDCPP", product="CPP", begin=days[0], end=days[0]),
            dict(order_id="ORDCTX", product="CTX", begin=days[0], end=days[0])]
    pd.DataFrame(rows).to_csv(orders, index=False)

    def add_round():
        time.sleep(4)
        shutil.copytree(staged / "ORDCPP2", raw / "ORDCPP2")
        shutil.copytree(staged / "ORDCTX2", raw / "ORDCTX2")
        pd.DataFrame(rows + [dict(order_id="ORDCPP2", product="CPP", begin=days[1], end=days[1]),
                             dict(order_id="ORDCTX2", product="CTX", begin=days[1], end=days[1])]).to_csv(orders,
                                                                                                         index=False)
    threading.Thread(target=add_round, daemon=True).start()
    s = pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1,
               wait_for_orders=True, keep_waiting=True, relist_minutes=0.02, max_wait_hours=25 / 3600, log=None)
    assert s["scenes_processed"] == 2 and s["processed_tars_total"] == 2, s


def test_crop_check_and_retire(tmp_path, monkeypatch):
    """Process, crop both TARs, re-run the correction from the crops (equal), plan and remove the raw TARs; the
    removed TARs then count as downloaded (never fetched again) and a re-run does nothing."""
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:2]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res, crops_dir = tmp_path / "raw", tmp_path / "results", tmp_path / "crops"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(s, cdir, 9000.0) for s in scenes])
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    kw = dict(scratch_dir=tmp_path / "scratch", download=False, workers=1, log=None)
    assert pp.run(orders, SITES, raw, res, **kw)["scenes_processed"] == 2
    ot = pp.read_orders(orders)
    plan0 = pp.raw_deletion_plan(raw, res, ot, crops_dir)
    assert not plan0.deletable.any() and set(plan0.reason) == {"not cropped"}
    for o, t in (("ORDCPP", "ORDCPP_1.tar"), ("ORDCTX", "ORDCTX_1.tar")):
        pp.crop_raw_tar(raw, o, t, crops_dir, SITES, half=20, workers=1, log=None)
    plan1 = pp.raw_deletion_plan(raw, res, ot, crops_dir)
    assert plan1.set_index("tar").reason.to_dict() == {
        "ORDCPP_1.tar": "correction from crops not checked (or not equal)",
        "ORDCTX_1.tar": "1 CPP TARs of these times not processed/checked"}
    chk = pp.check_against_crops(res, crops_dir, "ORDCPP", "ORDCPP_1.tar", SITES, tmp_path / "chk", workers=1)
    assert chk["equal"] and chk["n_equal"] == 2, chk
    plan = pp.raw_deletion_plan(raw, res, ot, crops_dir, pd.DataFrame([chk]))
    assert plan.deletable.all(), plan
    assert pp.retire_tars(raw, plan, log=None) == 2
    assert not (raw / "ORDCPP" / "ORDCPP_1.tar").exists() and (raw / "ORDCPP" / "retired.csv").exists()
    assert pp._order_complete(raw, "ORDCTX")

    def list_order(order, session=None):
        return pd.read_csv(raw / order / "tars.csv")
    monkeypatch.setattr(pp._orders, "list_order", list_order)
    lst = pp.listing(ot, raw, None, lambda *a: None)
    assert lst.local_ok.all() and len(lst) == 2
    s = pp.run(orders, SITES, raw, res, **kw)
    assert s["scenes_processed"] == 0 and s["processed_tars_total"] == 1


def test_process_crops_matches_raw(tmp_path):
    """CPP held only as crops (e.g. Drive): correcting it from crops gives the same parts as from the raw TARs;
    scenes without a CTX crop wait, and scenes already in another results folder are skipped."""
    from seviri_cpp_collocate.extraction.run import load_part
    scenes = sorted(Path(SCENE_DIR).glob("CPPin*.nc"))[:3]
    day = pd.Timestamp(scenes[0].name[5:13]).strftime("%Y-%m-%d")
    raw, res, crops_dir = tmp_path / "raw", tmp_path / "results", tmp_path / "crops"
    _tar(raw / "ORDCPP", "ORDCPP_1.tar", scenes)
    cdir = tmp_path / "ctxsrc"
    cdir.mkdir()
    _tar(raw / "ORDCTX", "ORDCTX_1.tar", [_fake_ctx(s, cdir, 9000.0) for s in scenes[:2]])   # no CTX for scene 3
    orders = tmp_path / "orders.csv"
    pd.DataFrame([dict(order_id="ORDCPP", product="CPP", begin=day, end=day),
                  dict(order_id="ORDCTX", product="CTX", begin=day, end=day)]).to_csv(orders, index=False)
    assert pp.run(orders, SITES, raw, res, scratch_dir=tmp_path / "scratch", download=False, workers=1,
                  log=None)["scenes_processed"] == 2
    for o, t in (("ORDCPP", "ORDCPP_1.tar"), ("ORDCTX", "ORDCTX_1.tar")):
        pp.crop_raw_tar(raw, o, t, crops_dir, SITES, half=20, workers=1, log=None)
    drive = tmp_path / "drive_results"
    s = pp.process_crops(crops_dir / "ORDCPP", crops_dir, drive, SITES, workers=1, log=None)
    assert s["processed"] == 2 and s["waiting_ctx"] == 1 and s["failed"] == 0, s
    for sc in scenes[:2]:
        with load_part(res / pp.CONFIG / "parts" / "points" / sc.name) as a, \
                load_part(drive / pp.CONFIG / "parts" / "points" / sc.name) as b:
            assert list(a.site_id.values) == list(b.site_id.values)
            for v in a.data_vars:
                assert np.array_equal(a[v].values, b[v].values, equal_nan=a[v].dtype.kind == "f"), v
    runs = pd.read_csv(drive / "crop_parallax_runs.csv")
    assert runs.n_scenes.sum() == 2 and runs.n_failed.sum() == 0
    # re-run: nothing new; with the raw results as skip list a fresh folder does nothing either
    assert pp.process_crops(crops_dir / "ORDCPP", crops_dir, drive, SITES, workers=1, log=None)["processed"] == 0
    s3 = pp.process_crops(crops_dir / "ORDCPP", crops_dir, tmp_path / "other", SITES, skip_results=[res], workers=1,
                          log=None)
    assert s3["processed"] == 0 and s3["done_before"] == 2 and s3["waiting_ctx"] == 1
    r = pp.assemble(SITES, drive, workers=1, log=None)
    assert r["n_scenes"] == 2 and (pp.table(r["points_file"]).parallax_status == 1).all()
