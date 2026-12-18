import numpy as np
import pandas as pd
import pytest

from preprocessing.readers import london, uci, usgs, evoxxl


def test_london_duplicates_across_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    times = pd.date_range("2020", periods=4, freq="30min")
    frame = pd.DataFrame(dict(id="a", tag="Std", t=times.strftime("%Y-%m-%d %H:%M:%S.0"), v=[0, 3, 2, 1]))
    frame.to_csv(raw / "a.csv", index=False)
    pd.concat([frame.iloc[-1:], frame.assign(id="b", tag="ToU")]).to_csv(raw / "b.csv", index=False)
    x, _ = london.read(tmp_path, times[::2])
    assert list(x) == ["a"] and x.iloc[0, 0] == 3 and np.isnan(x.iloc[1, 0])


def test_uci_activation(tmp_path):
    times = pd.date_range("2020", periods=8, freq="15min")
    pd.DataFrame({"m": [0, 0, 1, 2, 0, 0, 0, 4]}, index=times).to_csv(
        tmp_path / "LD2011_2014.txt", sep=";")
    x, _ = uci.read(tmp_path, times[::4])
    assert np.isnan(x.iloc[0, 0]) and x.iloc[1, 0] == 1


def test_usgs_inventory_and_duplicate(tmp_path):
    inv = tmp_path / "basin/station_metadata"
    flow = tmp_path / "basin/streamflow/current"
    inv.mkdir(parents=True)
    flow.mkdir(parents=True)
    (inv / "inventory.csv").write_text("site_no,begin\n001,2019-12-31\n002,2020-01-01\n")
    line = "USGS\t001\t2020-01-02\t0\tA\n"
    (flow / "a.rdb").write_text(line)
    dates = pd.date_range("2020", periods=2)
    x, history = usgs.read(tmp_path, dates)
    assert history["001"] == -1 and x["002"].isna().all() and x["001"].iloc[1] == 0
    (flow / "b.rdb").write_text(line)
    with pytest.raises(ValueError):
        usgs.read(tmp_path, dates)


def test_traffic_requires_all_observations(tmp_path):
    import json
    (tmp_path / "full_year").mkdir()
    cache = tmp_path / "caches/pems03/2021"
    cache.mkdir(parents=True)
    item = dict(year=2021, district="PEMS03", sensor_ids=[5], start="2021-01-01")
    (tmp_path / "full_year/catalog.json").write_text(json.dumps(dict(entries=[item])))
    times = pd.date_range("2021", periods=24, freq="5min")
    np.savez(cache / "data.npz", timestamps=times.as_unit("s").asi8, sensor_ids=[5],
             observed=np.arange(24)[:, None] > 0, y=np.ones((24, 1)))
    x, known = evoxxl.read(tmp_path, times[::12])
    assert known == {"5": 0} and np.isnan(x.iloc[0, 0]) and x.iloc[1, 0] == 1


def test_london_offgrid_only_households_keep_identity(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "part.csv").write_text(
        "id,tag,time,value\n"
        "A,Std,2020-01-01 00:07:00.0,12\n"
        "B,ToU,2020-01-01 00:03:00.0,7\n"
    )
    x, _ = london.read(tmp_path, pd.date_range("2020", periods=2, freq="h"))
    assert list(x) == ["A"] and x["A"].isna().all()
