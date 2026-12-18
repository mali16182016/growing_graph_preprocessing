import json

import pytest

from build_dataset import run
from preprocessing import inputs
from preprocessing.export import digest, load
from preprocessing.pipeline import READERS

NAME = "london_smart_meters"


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root = tmp_path / "source"
    path = root / NAME / "raw" / "nested" / "meter.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"abc")
    key = path.relative_to(root / NAME).as_posix()
    manifest = tmp_path / "baseline.json"
    manifest.write_text(json.dumps({NAME: {key: {"bytes": 3, "sha256": digest(path)}}}))
    monkeypatch.setattr(inputs, "MANIFEST", manifest)
    return root, path


def test_all_readers_have_baselines():
    baseline = load(inputs.MANIFEST)
    assert set(inputs.PATTERNS) == set(READERS) == set(baseline)
    assert len(baseline[NAME]) == 168


def test_strict_detects_same_size_change(sample):
    root, path = sample
    inputs.check_inputs(root, [NAME], strict=True)
    path.write_bytes(b"abd")
    inputs.check_inputs(root, [NAME])
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.check_inputs(root, [NAME], strict=True)


@pytest.mark.parametrize("change", ["missing", "unexpected", "size", "rename"])
def test_build_stops_before_output(sample, change):
    root, path = sample
    if change == "missing":
        path.unlink()
    elif change == "unexpected":
        path.with_name("extra.csv").write_bytes(b"abc")
    elif change == "rename":
        path.rename(path.with_name("other.csv"))
    else:
        path.write_bytes(b"abcd")
    output = root.parent / "output"
    with pytest.raises(ValueError, match="missing" if change == "rename" else change):
        run(root, output, [NAME])
    assert not output.exists()


def test_quick_check_skips_content_and_unrelated_files(sample, monkeypatch):
    root, path = sample
    path.with_suffix(".zip").write_bytes(b"ignored")
    monkeypatch.setattr(inputs, "digest", lambda _: pytest.fail("unexpected hash read"))
    inputs.check_inputs(root, [NAME])
