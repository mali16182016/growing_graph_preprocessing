"""Verify the five processed datasets and create a read-only manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from preprocessing_support.utils import DEFAULT_PROCESSED_ROOT, PROJECT_ROOT
from verify_processed import EXPECTED_DATASETS, load_summary, verify_dataset


def archive_manifest(source: Path, frozen_at: datetime) -> Path:
    archive_dir = PROJECT_ROOT / "processed_rebuild"
    archive_dir.mkdir(parents=True, exist_ok=True)
    timestamp = frozen_at.strftime("%Y%m%dT%H%M%S%fZ")
    archive = archive_dir / f"MANIFEST_{timestamp}.json"
    handle = archive.open("xb")
    try:
        with handle:
            handle.write(source.read_bytes())
        archive.chmod(stat.S_IREAD)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive


def publish_manifest(destination: Path, content: str, frozen_at: datetime) -> None:
    lock = destination.parent / ".freeze-writing"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Manifest publication is locked: {destination.parent}") from exc
    try:
        with tempfile.TemporaryDirectory(prefix=".manifest-", dir=destination.parent) as staging:
            staged = Path(staging) / destination.name
            staged.write_text(content, encoding="utf-8", newline="\n")
            staged.chmod(stat.S_IREAD)

            archive = None
            restore_mode = None
            if destination.exists():
                archive = archive_manifest(destination, frozen_at)
                previous_mode = stat.S_IMODE(destination.stat().st_mode)
                if os.name == "nt" and not previous_mode & stat.S_IWRITE:
                    # Windows cannot replace a read-only destination.
                    destination.chmod(previous_mode | stat.S_IWRITE)
                    restore_mode = previous_mode
            try:
                staged.replace(destination)
            except OSError:
                if restore_mode is not None:
                    destination.chmod(restore_mode)
                raise
            if archive is not None:
                print(f"Archived previous manifest: {archive}")
    finally:
        lock.unlink(missing_ok=True)


def freeze(root: Path) -> Path:
    root = root.resolve(strict=True)
    destination = root / "MANIFEST.json"
    datasets = {}
    for name in EXPECTED_DATASETS:
        folder = root / name
        summary = load_summary(folder / "dataset_summary.json")
        result = verify_dataset(folder, chunk_rows=20_000)
        if name == "evoxxltraffic" and result.get("leakage_audit", {}).get("source_type") != "official_full_year_prefilled":
            raise ValueError("Evo must pass the source provenance and split isolation audit before freezing")
        files = {}
        for path in sorted(folder.iterdir()):
            if path.is_file():
                with path.open("rb") as handle:
                    checksum = hashlib.file_digest(handle, "sha256").hexdigest()
                files[path.name] = {"bytes": path.stat().st_size, "sha256": checksum}
        prior = summary["prior_adj"]
        datasets[name] = {
            "T": summary["T"], "N": summary["N"], "frequency": summary["frequency"],
            "has_prior": prior["available"], "prior_type": prior["type"], "splits": summary["splits"],
            "verification_status": result["status"], "warnings": result["warnings"], "files": files,
        }
        if "leakage_audit" in result:
            audit = result["leakage_audit"]
            datasets[name]["source_type"] = audit["source_type"]
            datasets[name]["reporting_label"] = audit["reporting_label"]
    frozen_at = datetime.now(timezone.utc)
    manifest = {
        "schema_version": 1,
        "generated_at": frozen_at.isoformat(),
        "status": "PASS_WITH_WARNINGS" if any(item["warnings"] for item in datasets.values()) else "PASS",
        "datasets": datasets,
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    publish_manifest(destination, text, frozen_at)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    print(f"Frozen manifest: {freeze(parser.parse_args().processed_root)}")
