import numpy as np
import pandas as pd
import pytest
import xarray as xr

from seviri_cpp_collocate.extraction.run import run
from seviri_cpp_collocate.satellite.product_reader import Scene
from seviri_cpp_collocate.satellite.scan_time import (acq_time_table, interval_label, interval_start, observation_time,
                                                      scan_offset_seconds)
from tests.conftest import write_scene


def test_scan_table_shape_and_direction():
    t = acq_time_table()
    assert t.size == 3712
    ok = np.isfinite(t)
    # scanned south (high rows) to north (low rows): time never increases with row index; SEVIRI scans
    # three lines per mirror step, so groups of rows share one time
    d = np.diff(t[ok])
    assert np.all(d <= 0) and (d < 0).mean() > 0.3
    assert abs(t[1856] - 388.2569885) < 1e-3
    assert 26 < np.nanmin(t) < 27.5 and 749 < np.nanmax(t) < 751


def test_scan_offset_invalid_rows():
    off = scan_offset_seconds(np.array([-1, 0, 1856, 5000]))
    assert np.isnan(off[0]) and np.isnan(off[1]) and np.isfinite(off[2]) and np.isnan(off[3])
    with pytest.raises(ValueError):
        scan_offset_seconds(np.array([1]), n_rows=1000)


def test_observation_time_and_intervals_no_rounding():
    nominal = np.datetime64("2022-01-12T12:00:00")
    t, off = observation_time(nominal, np.array([1856, 300]))
    assert t[0] == np.datetime64("2022-01-12T12:06:28.257")
    # Europe (row 300) is scanned ~12 min after the nominal time; it stays in the 12:00 interval (no round-up)
    assert np.datetime64("2022-01-12T12:11") < t[1] < np.datetime64("2022-01-12T12:13")
    assert interval_start(t[1]) == np.datetime64("2022-01-12T12:00")
    assert interval_start(np.datetime64("2022-01-12T12:14:59.999")) == np.datetime64("2022-01-12T12:00")
    assert interval_start(np.datetime64("2022-01-12T12:15:00")) == np.datetime64("2022-01-12T12:15")
    assert interval_label(t[1], label="end") == np.datetime64("2022-01-12T12:15")
    assert interval_label(t[1], label="centre") == np.datetime64("2022-01-12T12:07:30")
    assert interval_start(np.datetime64("2022-01-12T12:11"), freq_minutes=10) == np.datetime64("2022-01-12T12:10")


def test_nominal_time_from_file_and_mismatch(tmp_path):
    p = write_scene(tmp_path / "CPPin20220112121500405SVMSGI1MD.nc", time="2022-01-12T12:15:00")
    with Scene(p) as s:
        assert s.nominal_time == np.datetime64("2022-01-12T12:15:00")
    import netCDF4
    d = netCDF4.Dataset(p, "a")
    d.time_coverage_start = "2022-01-12T12:30:00Z"
    d.close()
    with pytest.raises(ValueError, match="time_coverage_start"):
        Scene(p)


def test_outputs_carry_nominal_effective_and_difference(scene_const, tmp_path):
    pts = pd.DataFrame(dict(site_id=["eq", "eu", "south"], latitude=[0.0, 50.0, -30.0], longitude=[0.0, 10.0, 20.0]))
    s = run([scene_const], tmp_path / "o", points=pts, workers=1, log=lambda *a: None)
    ds = xr.load_dataset(s["points_file"])
    nominal = ds.time.values[0]
    obs = ds.observation_time.values[:, 0]
    dt = (obs - nominal) / np.timedelta64(1, "s")
    assert np.allclose(dt, ds.scan_offset_s.values[:, 0], atol=0.002)
    assert dt[2] < dt[0] < dt[1]  # south first, then equator, then Europe
    assert np.all(ds.interval_start.values[:, 0] == np.datetime64("2022-01-12T12:00"))
