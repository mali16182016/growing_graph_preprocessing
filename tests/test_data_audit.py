from __future__ import annotations

import csv
import json
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from preprocessing_support.data_audit.adapters import item
from preprocessing_support.data_audit.config import (
    DEFAULT_CONFIG, PROJECT_ROOT, Target, load_settings, output_path, select_targets,
)
from preprocessing_support.data_audit.inventory import build_target
from preprocessing_support.data_audit.readers import (
    file_format, gis_profile, npy_header, numpy_headers, safe_npz_array, table_profile,
)
from preprocessing_support.data_audit.readiness import audit_target, decide_levels
from preprocessing_support.data_audit.statistics import wide_statistics
from preprocessing_support.run_data_audit import main


@pytest.fixture
def local_tmp():
    with tempfile.TemporaryDirectory(prefix="audit_test_", dir=PROJECT_ROOT) as directory:
        yield Path(directory)


def test_configuration_and_output_boundaries(local_tmp):
    settings = load_settings(DEFAULT_CONFIG)
    targets = select_targets(settings, ["usgs_nhdplus"])
    assert [target.subset for target in targets] == ["allegheny_0501", "upper_ohio_0503"]
    assert all(target.name == "usgs_nhdplus" for target in targets)
    assert output_path(str(local_tmp / "report"), settings, targets) == local_tmp / "report"
    for path in [PROJECT_ROOT / "processed" / "reports", PROJECT_ROOT.parent / "audit_outside", targets[0].root]:
        with pytest.raises(ValueError):
            output_path(str(path), settings, targets)
    with pytest.raises(ValueError, match="enabled configuration"):
        select_targets(settings, ["unknown"])


def test_file_types_and_npy_headers_do_not_load_objects(local_tmp):
    assert file_format(local_tmp / "items.tar.gz") == "tar"
    for name in ("table.csv", "table.tsv", "sample.jsonl", "sample.xlsx", "a.parquet", "hydro.gdb", "data.gpkg", "map.shp"):
        assert file_format(local_tmp / name) == name.rsplit(".", 1)[-1]
    archive = local_tmp / "signals.npz"
    np.savez(archive, y=np.zeros((3, 2), dtype=np.float32), text=np.array([{"key": 1}], dtype=object))
    headers = numpy_headers(archive)
    assert headers["y"]["shape"] == [3, 2]
    assert headers["text"]["object_dtype"]
    assert safe_npz_array(archive, "text", headers["text"], 10_000) is None
    assert safe_npz_array(archive, "y", headers["y"], 1) is None
    assert safe_npz_array(archive, "y", headers["y"], 10_000).shape == (3, 2)


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_npy_header_reads_all_supported_format_versions(version):
    dtype = [("\u6c34\u4f4d", "<f4")] if version == (3, 0) else np.float32
    values = np.asfortranarray(np.zeros((3, 2), dtype=dtype))
    handle = BytesIO()
    np.lib.format.write_array(handle, values, version=version, allow_pickle=False)
    handle.seek(0)

    header = npy_header(handle)

    assert header["shape"] == [3, 2]
    assert header["dtype"] == str(values.dtype)
    assert header["fortran_order"]
    assert header["nbytes"] == values.nbytes
    assert header["data_offset"] + values.nbytes == len(handle.getvalue())
    assert handle.read() == values.tobytes(order="F")


def test_npy_header_caps_length_and_detects_truncation():
    start = np.lib.format.magic(2, 0)
    with pytest.raises(ValueError, match="exceeds"):
        npy_header(BytesIO(start + (1 << 30).to_bytes(4, "little")))
    with pytest.raises(ValueError, match="Truncated NPY header"):
        npy_header(BytesIO(start + (10).to_bytes(4, "little") + b"{"))
    with pytest.raises(ValueError, match="Invalid NPY v3 header syntax"):
        npy_header(BytesIO(np.lib.format.magic(3, 0) + (1).to_bytes(4, "little") + b"{"))


def test_inventory_records_bad_empty_partial_json_and_archive_twins(local_tmp):
    source = local_tmp / "raw_set"
    source.mkdir()
    (source / "empty.csv").touch()
    (source / "broken.zip").write_bytes(b"PK not an archive")
    (source / "transfer.csv.part").write_bytes(b"partial")
    (source / "metadata.json").write_text('{"dataset_version":"1"}', encoding="utf-8")
    (source / "times.csv").write_text("time,N1,N2\n2020-01-01,1,0\n", encoding="utf-8")
    (source / "extracted").mkdir()
    (source / "extracted" / "times.csv").write_bytes((source / "times.csv").read_bytes())
    with zipfile.ZipFile(source / "data.zip", "w") as archive:
        archive.write(source / "times.csv", "times.csv")
    target = Target("hzmb", source)
    result = build_target(target, load_settings(DEFAULT_CONFIG), {})
    by_name = {row["relative_path"]: row for row in result["files"]}
    assert by_name["empty.csv"]["integrity_status"] == "EMPTY"
    assert by_name["broken.zip"]["readability_status"] == "UNREADABLE"
    assert by_name["transfer.csv.part"]["integrity_status"] == "INCOMPLETE"
    assert by_name["data.zip"]["duplicate_candidate"]
    assert result["profiles"]["metadata.json"]["top_level_keys"] == ["dataset_version"]
    assert table_profile(source / "times.csv", 2)["columns"] == ["time", "N1", "N2"]
    assert build_target(target, load_settings(DEFAULT_CONFIG), {}, result)["cache_reused"]
    with (source / "times.csv").open("a", encoding="utf-8") as handle:
        handle.write("2020-01-02,2,1\n")
    assert not build_target(target, load_settings(DEFAULT_CONFIG), {}, result)["cache_reused"]


def test_gis_dependency_is_not_reported_as_missing_data(local_tmp):
    gdb = local_tmp / "example.gdb"
    gdb.mkdir()
    (gdb / "a00000001.gdbtable").write_bytes(b"\0NHDFlowline\0")
    with patch.dict("sys.modules", {"pyogrio": None}):
        profile = gis_profile(gdb, True)
    assert profile["status"] == "DEPENDENCY_MISSING"
    assert "NHDFlowline" in profile["catalog_hints"]
    result = build_target(Target("allegheny_0501", local_tmp), load_settings(DEFAULT_CONFIG), {})
    assert len(result["files"]) == 1
    assert result["files"][0]["relative_path"] == "example.gdb"
    assert result["physical_file_count"] == 1


def test_missing_dataset_and_no_physical_graph_status(local_tmp):
    settings = load_settings(DEFAULT_CONFIG)
    target = Target("london_smart_meters", local_tmp / "missing")
    inventory = build_target(target, settings, {})
    assert inventory["status"] == "DATASET_NOT_FOUND"
    result = audit_target(target, inventory, settings)
    assert result["mts_forecasting_readiness"] == "NOT_EVALUATED"
    requirements = {f"D{n}": item("PRESENT") for n in range(1, 8)}
    requirements["D6"] = item("NOT_APPLICABLE")
    decisions = decide_levels(requirements, {"growth": "FIRST_VALID_OBSERVATION_PROXY"})
    assert decisions["graph_learning_readiness"] == "READY"
    assert decisions["growing_graph_forecasting_readiness"] == "CONDITIONALLY_READY"
    requirements["D3"] = item("UNVERIFIED")
    assert decide_levels(requirements, {})["mts_forecasting_readiness"] == "INSUFFICIENT_EVIDENCE"


def test_wide_uci_preserves_zero_and_chunk_boundaries(local_tmp):
    path = local_tmp / "LD.txt"
    path.write_text(
        '"";"a";"b";"c"\n'
        '"2020-01-01 00:00:00";0;0;0\n'
        '"2020-01-01 00:15:00";1,5;0;0\n'
        '"2020-01-01 00:30:00";0;0;1,5\n'
        '"2020-01-01 00:45:00";1,5;0;0\n', encoding="utf-8",
    )
    result = wide_statistics(path, ["", "a", "b", "c"], 4, 2, uci=True)
    assert result["scope"] == "full file"
    assert result["all_zero_series"] == 1
    assert result["leading_zero_cells"] == 3
    assert result["internal_zero_cells"] == 1
    assert result["trailing_zero_cells"] == 1
    assert result["cadence"]["modal_seconds"] == 900
    assert wide_statistics(path, ["", "a", "b", "c"], 3, 2, uci=True)["scope"] == "bounded prefix"


def test_independent_cli_stages_outputs_and_cache(local_tmp):
    raw = local_tmp / "data"
    hzmb = raw / "hzmb"
    hzmb.mkdir(parents=True)
    path = hzmb / "aligned_absolute_wide_deduplicated.csv"
    path.write_text("time,E1S1,E1S2\n2020-01-01,0,\n2020-01-02,1,2\n", encoding="utf-8")
    before = path.read_bytes(), path.stat().st_mtime_ns
    config = local_tmp / "config.json"
    config.write_text(json.dumps({"datasets_root": str(raw), "datasets": {"hzmb": {"path": "hzmb"}}}),
                      encoding="utf-8")
    inventory_dir, readiness_dir = local_tmp / "inventory_run", local_tmp / "readiness_run"
    assert main(["--config", str(config), "--stage", "inventory", "--output-dir", str(inventory_dir)]) == 0
    inventory_file = inventory_dir / "inventory" / "dataset_inventory.json"
    assert inventory_file.is_file()
    assert main(["--config", str(config), "--stage", "readiness", "--inventory-file", str(inventory_file),
                 "--output-dir", str(readiness_dir)]) == 0
    run = json.loads((readiness_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert run["inventory_reused"] == ["hzmb"]
    with (readiness_dir / "readiness" / "data_requirements_matrix.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    assert {row["requirement_id"] for row in rows} == {f"D{i}" for i in range(1, 8)}
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert main(["--config", str(config), "--output-dir", str(readiness_dir)]) == 0
    new_manifest = (readiness_dir / "run_manifest.json").read_bytes()
    assert json.loads(new_manifest)["stage"] == "all"
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--output-dir", str(readiness_dir), "--no-overwrite"])
    assert exc.value.code == 2
    assert (readiness_dir / "run_manifest.json").read_bytes() == new_manifest


def test_default_output_is_fixed_and_refreshes_only_requested_stages(local_tmp):
    output = local_tmp / "audit"
    hzmb = local_tmp / "raw" / "hzmb"
    hzmb.mkdir(parents=True)
    (hzmb / "aligned_absolute_wide_deduplicated.csv").write_text(
        "time,E1S1,E1S2\n2020-01-01,0,\n2020-01-02,1,2\n", encoding="utf-8",
    )
    config = local_tmp / "config.json"
    config.write_text(json.dumps({
        "datasets_root": str(local_tmp / "raw"),
        "output_dir": str(output),
        "datasets": {"hzmb": {"path": "hzmb"}, "london_smart_meters": {"path": "london"}},
    }), encoding="utf-8")
    args = ["--config", str(config)]
    assert main(args) == 0

    quick = output / "quick"
    inventory = quick / "inventory" / "dataset_inventory.json"
    inventory_bytes = inventory.read_bytes()
    original_manifest = json.loads((quick / "run_manifest.json").read_text(encoding="utf-8"))
    stale_report = quick / "readiness" / "london_smart_meters_readiness.md"
    assert stale_report.is_file()
    notes = quick / "readiness" / "notes.md"
    notes.write_text("Keep this file", encoding="utf-8")

    assert main([*args, "--stage", "readiness", "--dataset", "hzmb"]) == 0
    refreshed = json.loads((quick / "run_manifest.json").read_text(encoding="utf-8"))
    assert refreshed["stage"] == "readiness"
    assert refreshed["datasets"] == ["hzmb"]
    assert refreshed["inventory_reused"] == ["hzmb"]
    assert refreshed["inventory_fingerprints"]["hzmb"] == original_manifest["inventory_fingerprints"]["hzmb"]
    assert inventory.read_bytes() == inventory_bytes
    assert not stale_report.exists()
    assert notes.read_text(encoding="utf-8") == "Keep this file"

    assert main([*args, "--mode", "detailed", "--stage", "inventory"]) == 0
    assert {path.name for path in output.iterdir()} == {"quick", "detailed"}
    assert not (quick / ".audit-writing").exists()
