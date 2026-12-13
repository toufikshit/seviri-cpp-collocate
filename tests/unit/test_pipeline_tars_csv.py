"""tars.csv read/write in the parallax pipeline (0.6.1: race between downloader and processing job)."""
import pandas as pd

from seviri_cpp_collocate import parallax_pipeline as pp


def test_empty_tars_csv_means_not_complete(tmp_path):
    od = tmp_path / "ORD1"
    od.mkdir()
    (od / "tars.csv").write_text("")          # what a reader saw while the downloader was rewriting it
    assert pp._order_complete(tmp_path, "ORD1") is False
    assert pp._read_tars(od / "tars.csv").empty


def test_missing_tars_csv_means_not_complete(tmp_path):
    (tmp_path / "ORD2").mkdir()
    assert pp._order_complete(tmp_path, "ORD2") is False


def test_atomic_write_round_trip_and_no_tmp_left(tmp_path):
    df = pd.DataFrame(dict(tar=["a.tar", "b.tar"], size_bytes=[1, 2]))
    pp._write_csv_atomic(df, tmp_path / "tars.csv")
    pp._write_csv_atomic(df.iloc[:1], tmp_path / "tars.csv")   # overwrite works
    assert pp._read_tars(tmp_path / "tars.csv").tar.tolist() == ["a.tar"]
    assert [p.name for p in tmp_path.iterdir()] == ["tars.csv"]


def test_order_complete_with_verified_tar(tmp_path):
    od = tmp_path / "ORD3"
    od.mkdir()
    (od / "x.tar").write_bytes(b"12345")
    pp._write_csv_atomic(pd.DataFrame(dict(tar=["x.tar"], size_bytes=[5])), od / "tars.csv")
    pd.DataFrame([dict(file="x.tar", kind="tar", tar="x.tar", size_bytes=5, status="ok")]).to_csv(
        od / "manifest.csv", index=False)
    assert pp._order_complete(tmp_path, "ORD3") is True
