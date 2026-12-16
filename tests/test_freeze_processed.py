import json
import re
import stat
from pathlib import Path

import pytest

import freeze_processed as freezer


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "processed"
    dataset = root / "hzmb"
    dataset.mkdir(parents=True)
    values = dataset / "values.npy"
    values.write_bytes(b"fixture values")
    (dataset / "dataset_summary.json").write_text(
        json.dumps({
            "T": 15, "N": 3, "frequency": "1D", "splits": {"test_start": 12},
            "prior_adj": {"available": False, "type": None},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(freezer, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(freezer, "EXPECTED_DATASETS", ("hzmb",))
    monkeypatch.setattr(freezer, "verify_dataset", lambda *_args, **_kwargs: {"status": "PASS", "warnings": []})
    return root, values


def test_refreeze_archives_the_previous_manifest(snapshot):
    root, values = snapshot
    archive_dir = root.parent / "processed_rebuild"
    manifest = freezer.freeze(root)
    previous = manifest.read_bytes()
    assert not archive_dir.exists()

    assert freezer.freeze(root) == manifest
    archives = list(archive_dir.iterdir())
    assert len(archives) == 1
    archive = archives[0]
    assert re.fullmatch(r"MANIFEST_\d{8}T\d{12}Z\.json", archive.name)
    assert archive.read_bytes() == previous
    assert not (archive.stat().st_mode & stat.S_IWRITE)
    assert not (manifest.stat().st_mode & stat.S_IWRITE)
    assert values.read_bytes() == b"fixture values"
    assert json.loads(manifest.read_bytes())["datasets"] == json.loads(previous)["datasets"]


def test_failed_validation_leaves_existing_manifest_in_place(snapshot, monkeypatch):
    root, _ = snapshot
    manifest = freezer.freeze(root)
    previous = manifest.read_bytes()

    def fail_verification(*args, **kwargs):
        raise AssertionError("invalid dataset")

    monkeypatch.setattr(freezer, "verify_dataset", fail_verification)
    with pytest.raises(AssertionError, match="invalid dataset"):
        freezer.freeze(root)
    assert manifest.read_bytes() == previous
    assert not (root.parent / "processed_rebuild").exists()


def test_failed_publication_preserves_manifest_and_read_only_mode(snapshot, monkeypatch):
    root, _ = snapshot
    manifest = freezer.freeze(root)
    previous = manifest.read_bytes()

    def fail_replace(_source, _destination):
        raise PermissionError("destination unavailable")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError, match="destination unavailable"):
        freezer.freeze(root)
    assert manifest.read_bytes() == previous
    assert not (manifest.stat().st_mode & stat.S_IWRITE)
    assert {path.name for path in root.iterdir()} == {"hzmb", "MANIFEST.json"}
