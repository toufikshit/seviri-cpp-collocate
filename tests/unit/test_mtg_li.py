"""MTG LI LFL reading, per-minute site features and DSD merge, on synthetic files in the genuine LFL schema."""
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from seviri_cpp_collocate import mtg_li
from seviri_cpp_collocate.mtg_li.access import local_name, parse_local_name
from seviri_cpp_collocate.mtg_li.features import coverage_per_minute
from seviri_cpp_collocate.mtg_li.merge import add_window_counts

EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
SITE = dict(site_id="S1", latitude=46.0, longitude=14.5)


def write_lfl(path, flashes, warn=0):
    """flashes: list of dicts(time, lat, lon, conf, radiance, dur, fp, ng, ne). Same dtypes/attrs as LI-2-LFL BODY."""
    n = len(flashes)
    with h5py.File(path, "w") as f:
        t = np.array([(pd.Timestamp(x["time"], tz="UTC") - EPOCH).total_seconds() for x in flashes], "f8")
        f["flash_time"] = t
        for name, key in (("latitude", "lat"), ("longitude", "lon")):
            v = f.create_dataset(name, data=np.array([round(x[key] / 0.0027) for x in flashes], ">i2").reshape(n))
            v.attrs["scale_factor"] = np.array([0.0027], "f4"); v.attrs["add_offset"] = np.array([0.0], "f4")
            v.attrs["_FillValue"] = np.array([-32767], ">i2")
        c = f.create_dataset("flash_filter_confidence", data=np.array([255 if x.get("conf", 0) is None else round(x.get("conf", 0) / 0.004) for x in flashes], "u1").reshape(n))
        c.attrs["scale_factor"] = np.array([0.004], "f4"); c.attrs["add_offset"] = np.array([0.0], "f4")
        c.attrs["_FillValue"] = np.array([255], "u1")
        r = f.create_dataset("radiance", data=np.array([x.get("radiance", 100) for x in flashes], "u2").reshape(n))
        r.attrs["_FillValue"] = np.array([65535], "u2"); r.attrs["scale_factor"] = np.array([1.0], "f4")
        f["flash_duration"] = np.array([x.get("dur", 100) for x in flashes], "u2").reshape(n)
        f["flash_footprint"] = np.array([x.get("fp", 5) for x in flashes], "u2").reshape(n)
        f["number_of_groups"] = np.array([x.get("ng", 3) for x in flashes], "u2").reshape(n)
        f["number_of_events"] = np.array([x.get("ne", 9) for x in flashes], "u2").reshape(n)
        for w in ("l1b_geolocation_warning", "l1b_missing_warning", "l1b_radiometric_warning"):
            f[w] = np.int8(warn)


def km_north(km):
    return SITE["latitude"] + km / 111.195


@pytest.fixture
def day_files(tmp_path):
    day = pd.Timestamp("2025-07-15", tz="UTC")
    a, b = day + pd.Timedelta("12:00:03"), day + pd.Timedelta("12:10:03")
    p1 = tmp_path / local_name("LFL", a, b)
    write_lfl(p1, [
        dict(time="2025-07-15 12:01:10", lat=km_north(3), lon=14.5, conf=0.0, radiance=50),    # 3 km, minute 12:01
        dict(time="2025-07-15 12:01:50", lat=km_north(15), lon=14.5, conf=0.0, radiance=70),   # 15 km, minute 12:01
        dict(time="2025-07-15 12:01:59", lat=km_north(8), lon=14.5, conf=1.0),                 # low confidence
        dict(time="2025-07-15 12:05:00", lat=km_north(45), lon=14.5, conf=0.052),              # 45 km, minute 12:05
        dict(time="2025-07-15 12:07:30", lat=10.0, lon=-20.0, conf=0.0),                       # far away
    ])
    # a second file later the same day with an L1b warning, and a gap between the two (12:10:03 - 12:20:03 missing)
    a2, b2 = day + pd.Timedelta("12:20:03"), day + pd.Timedelta("12:30:03")
    p2 = tmp_path / local_name("LFL", a2, b2)
    write_lfl(p2, [dict(time="2025-07-15 12:21:00", lat=km_north(1), lon=14.5)], warn=1)
    return [p1, p2], day


def test_local_name_roundtrip():
    a, b = pd.Timestamp("2025-07-15 12:50:03", tz="UTC"), pd.Timestamp("2025-07-15 13:00:03", tz="UTC")
    assert parse_local_name(local_name("LFL", a, b)) == (a, b)


def test_read_lfl_scales(day_files):
    df, meta = mtg_li.read_lfl(day_files[0][0])
    assert len(df) == 5 and meta == {"l1b_geolocation_warning": 0, "l1b_missing_warning": 0, "l1b_radiometric_warning": 0}
    assert abs(df.lat.iloc[0] - km_north(3)) < 0.0014 and df.confidence.max() == pytest.approx(1.0, abs=1e-6)
    assert df.time.iloc[0] == pd.Timestamp("2025-07-15 12:01:10", tz="UTC")


def test_coverage_partial_minutes():
    day = pd.Timestamp("2025-07-15", tz="UTC")
    cov = coverage_per_minute([(day + pd.Timedelta("12:00:03"), day + pd.Timedelta("12:10:03"))], day)
    assert cov[720] == pytest.approx(57 / 60) and cov[721] == 1 and cov[730] == pytest.approx(3 / 60) and cov[731] == 0


def test_day_features(day_files):
    files, day = day_files
    ds = mtg_li.day_features(files, pd.DataFrame([SITE]), day)
    s = ds.sel(site="S1")
    m = lambda hhmm: pd.Timestamp(f"2025-07-15 {hhmm}")  # noqa: E731
    assert float(s.li_n_flash_r5km.sel(time=m("12:01"))) == 1
    assert float(s.li_n_flash_r20km.sel(time=m("12:01"))) == 2          # the low-confidence flash is excluded
    assert float(s.li_n_flash_all_r50km.sel(time=m("12:01"))) == 3      # ... but counted in "all"
    assert float(s.li_n_flash_r50km.sel(time=m("12:05"))) == 1 and float(s.li_n_flash_r30km.sel(time=m("12:05"))) == 0
    assert float(s.li_nearest_flash_km.sel(time=m("12:01"))) == pytest.approx(3, abs=0.2)
    assert float(s.li_radiance_sum_r20km.sel(time=m("12:01"))) == 120
    assert float(s.li_n_flash_r20km.sel(time=m("12:03"))) == 0           # covered, no flash -> 0
    assert np.isnan(float(s.li_n_flash_r20km.sel(time=m("12:15"))))       # gap between files -> NaN
    assert np.isnan(float(s.li_n_flash_r20km.sel(time=m("03:00"))))       # no file at all -> NaN
    assert int(ds.li_l1b_warning.sel(time=m("12:25"))) == 1 and int(ds.li_l1b_warning.sel(time=m("12:05"))) == 0
    assert ds.sizes["time"] == 1440


def test_missing_confidence_is_kept(tmp_path):
    """2024 LFL files carry no flash_filter_confidence (raw 255 everywhere): such flashes must be counted, not dropped."""
    day = pd.Timestamp("2024-09-05", tz="UTC")
    p = tmp_path / local_name("LFL", day + pd.Timedelta("12:00:03"), day + pd.Timedelta("12:10:03"))
    write_lfl(p, [dict(time="2024-09-05 12:01:10", lat=km_north(3), lon=14.5, conf=None),
                  dict(time="2024-09-05 12:01:20", lat=km_north(12), lon=14.5, conf=None),
                  dict(time="2024-09-05 12:01:30", lat=km_north(4), lon=14.5, conf=1.0)])
    df, _ = mtg_li.read_lfl(p)
    assert df.confidence.isna().sum() == 2
    s = mtg_li.day_features([p], pd.DataFrame([SITE]), day).sel(site="S1", time=pd.Timestamp("2024-09-05 12:01"))
    assert float(s.li_n_flash_r5km) == 1 and float(s.li_n_flash_r20km) == 2        # NaN-confidence kept, conf=1 dropped
    assert float(s.li_n_flash_all_r5km) == 2 and float(s.li_n_flash_all_r20km) == 3
    assert float(s.li_n_flash_noconf_r50km) == 2
    assert float(s.li_nearest_flash_km) == pytest.approx(3, abs=0.2)


def test_window_counts_and_merge(day_files):
    files, day = day_files
    li = mtg_li.day_features(files, pd.DataFrame([SITE]), day).sel(site="S1")
    w = add_window_counts(li)
    m = lambda hhmm: pd.Timestamp(f"2025-07-15 {hhmm}")  # noqa: E731
    assert float(w.li_n_flash_r20km_pm1min.sel(time=m("12:02"))) == 2    # 12:01 flashes seen from 12:02
    assert float(w.li_n_flash_r20km_pm1min.sel(time=m("12:03"))) == 0
    # L2E-like dataset: 3 rainy minutes, one of them off the full minute, one outside LI coverage
    t = pd.to_datetime(["2025-07-15 12:01:00", "2025-07-15 12:05:30", "2025-07-15 12:15:00"])
    l2e = xr.Dataset({"R": ("time", [5.0, 1.0, 2.0]),
                      "drop_number_concentration": (("time", "diameter_bin_center"), np.ones((3, 4)))},
                     coords={"time": t, "diameter_bin_center": [0.5, 1, 1.5, 2]})
    out = mtg_li.merge_station(l2e, li)
    assert out.sizes == {"time": 3, "diameter_bin_center": 4}
    assert out.li_n_flash_r20km.values[0] == 2 and out.li_n_flash_r50km.values[1] == 1 and np.isnan(out.li_n_flash_r20km.values[2])
    assert out.attrs["li_l2e_timesteps_not_on_minute"] == 1
    flat = mtg_li.to_flat_table(out)
    assert "drop_number_concentration" not in flat and {"R", "li_n_flash_r20km", "li_coverage"} <= set(flat.columns)


def test_rain_days():
    from seviri_cpp_collocate.mtg_li.dsd import rain_days
    t = pd.to_datetime(["2024-07-03 10:00", "2024-07-05 10:00", "2024-07-05 11:00", "2024-07-06 00:00"])
    ds = xr.Dataset({"R": ("time", [3.0, 0.05, 0.2, 0.0])}, coords={"time": t})
    assert rain_days(ds, start="2024-07-04") == [pd.Timestamp("2024-07-05")]


def test_disdrodb_l2e_layout_velocity_method():
    """disdrodb 0.5.2 L2E: R etc. on (time, velocity_method); TKE on (time, velocity_method, source)."""
    from seviri_cpp_collocate.mtg_li.dsd import rain_days, time_series
    t = pd.to_datetime(["2024-07-05 10:00", "2024-07-06 10:00"])
    vm = ["theoretical_velocity", "measured_velocity"]
    ds = xr.Dataset({"R": (("time", "velocity_method"), [[0.05, 3.0], [2.0, 0.0]]),
                     "TKE": (("time", "velocity_method", "source"), np.arange(8.0).reshape(2, 2, 2)),
                     "drop_number_concentration": (("time", "diameter_bin_center", "velocity_method"), np.ones((2, 3, 2))),
                     "N": ("time", [10, 20])},
                    coords={"time": t, "velocity_method": vm, "source": ["drop_number_concentration", "drop_number"],
                            "diameter_bin_center": [0.5, 1.0, 1.5]})
    assert list(time_series(ds, "R")) == [0.05, 2.0]
    assert rain_days(ds) == [pd.Timestamp("2024-07-06")]          # theoretical-velocity R, not measured
    flat = mtg_li.to_flat_table(ds)
    assert {"R_theoretical_velocity", "R_measured_velocity", "N", "TKE_theoretical_velocity_drop_number"} <= set(flat.columns)
    assert not any(c.startswith("drop_number_concentration") for c in flat.columns)   # spectra stay in the netCDF
    assert flat.R_measured_velocity.tolist() == [3.0, 0.0]


def test_credentials_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EUMETSAT_CONSUMER_KEY", "k"); monkeypatch.setenv("EUMETSAT_CONSUMER_SECRET", "s")
    assert mtg_li.credentials() == ("k", "s")
    monkeypatch.delenv("EUMETSAT_CONSUMER_KEY"); monkeypatch.delenv("EUMETSAT_CONSUMER_SECRET")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(PermissionError):
        mtg_li.credentials()


@pytest.mark.integration
def test_genuine_lfl_file(tmp_path):
    """SCC_LI_LFL_FILE: a genuine LI-2-LFL BODY netCDF (any name); checks reading + a 1-day feature pass."""
    src = os.environ.get("SCC_LI_LFL_FILE")
    if not src:
        pytest.skip("SCC_LI_LFL_FILE not set")
    df, meta = mtg_li.read_lfl(src)
    assert len(df) > 0 and df.lat.between(-90, 90).all() and df.confidence.between(0, 1).all()
    a, b = df.time.min().floor("min"), df.time.max().ceil("min")
    dst = tmp_path / local_name("LFL", a, b)
    shutil.copy(src, dst)
    sites = pd.DataFrame([dict(site_id="X", latitude=float(df.lat.iloc[0]), longitude=float(df.lon.iloc[0]))])
    ds = mtg_li.day_features([dst], sites, a.normalize())
    assert float(ds.li_n_flash_all_r50km.sum()) >= 1
    # every flash of the file within 50 km of the site, recounted independently
    d = mtg_li.haversine_km(sites.latitude[0], sites.longitude[0], df.lat.to_numpy(), df.lon.to_numpy())
    assert float(ds.li_n_flash_all_r50km.sum()) == int((d <= 50).sum())
    assert float(ds.li_n_flash_r10km.sum()) == int(((d <= 10) & (df.confidence <= 0.5)).sum())


def test_run_station_home_per_station_and_retry_force(monkeypatch, tmp_path):
    """Parallel stations must not share HOME (disdrodb rewrites ~/.config_disdrodb.yml); partial products -> force."""
    import json
    import subprocess

    from seviri_cpp_collocate.mtg_li import dsd

    calls = []

    def fake_run(cmd, env=None, **kw):
        calls.append((env["HOME"], json.loads(cmd[-1])))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(dsd.subprocess, "run", fake_run)
    arch = tmp_path / "DISDRODB"
    (arch / "V0/ITALY/GID/L0A/TC-MI3").mkdir(parents=True)          # left over from a failed attempt
    for st in ("TC-NI", "TC-MI3"):
        dsd.run_station("py", str(tmp_path / "home"), str(arch), "meta", "prod", "ITALY", "GID", st)
    (h1, c1), (h2, c2) = calls
    assert h1 != h2 and Path(h1).parent == Path(h2).parent == tmp_path / "home"
    assert c1["force"] is False and c2["force"] is True
