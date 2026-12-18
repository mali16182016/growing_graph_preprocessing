import json
import numpy as np
import pandas as pd
import pytest

from build_dataset import run
from preprocessing import inputs
from preprocessing.export import digest
from preprocessing.pipeline import settings


def test_end_to_end_offline(tmp_path, monkeypatch):
    source = tmp_path / "raw"
    root = source / "hzmb"
    root.mkdir(parents=True)
    cfg = settings("hzmb")
    times = pd.date_range(cfg["start"], periods=cfg["bounds"][-1], freq="D")
    frame = pd.DataFrame({"b": np.arange(len(times), dtype=float), "a": np.nan}, index=times)
    frame.loc[times[10], "a"] = 0
    frame.loc[times[-3], "a"] = 4
    frame.to_csv(root / "aligned_absolute_wide_deduplicated.csv", index_label="time")
    raw = root / "aligned_absolute_wide_deduplicated.csv"
    manifest = tmp_path / "fixture.json"
    manifest.write_text(json.dumps({"hzmb": {raw.name: {"bytes": raw.stat().st_size, "sha256": digest(raw)}}}))
    monkeypatch.setattr(inputs, "MANIFEST", manifest)
    out = tmp_path / "out"
    run(source, out, ["hzmb"])
    run(source, out, ["hzmb"], verify_only=True)
    other = tmp_path / "other"
    run(source, other, ["hzmb"])
    assert (out / "protocol.json").read_bytes() == (other / "protocol.json").read_bytes()
    meta = json.loads((out / "hzmb/dataset_meta.json").read_text())
    assert meta["dev_end_idx"] == cfg["bounds"][3]
    assert set(pd.read_csv(out / "hzmb/anchors_dev.csv").fold) == {"A"}
    with pytest.raises(FileExistsError):
        run(source, out, ["hzmb"])
    with pytest.raises(ValueError):
        run(source, source / "out", ["hzmb"])
    (out / "hzmb/ids.json").write_text("[]")
    with pytest.raises(ValueError):
        run(source, out, ["hzmb"], verify_only=True)
