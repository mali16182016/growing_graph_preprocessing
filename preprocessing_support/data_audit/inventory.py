"""Inventory stage and cache fingerprints."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .config import Target
from .readers import container_profile, file_format, read_json, sha256, table_profile


SCHEMA_VERSION = 1
CONTAINERS = {"npy", "npz", "zip", "gzip", "gz", "tar", "gdb", "gpkg", "shp", "xlsx", "parquet"}
TABLES = {"csv", "tsv", "txt", "rdb"}
PROFILE_SETTINGS = (
    "gis", "checksums", "sample_rows", "profiles_per_category", "large_file_bytes", "max_metadata_bytes",
    "_profile_dependencies",
)
FILE_FIELDS = (
    "dataset_name", "dataset_subset", "relative_path", "file_name", "file_extension",
    "file_size_bytes", "last_modified_time", "file_category", "readability_status",
    "integrity_status", "duplicate_candidate", "notes", "sha256", "declared_sha256",
)


def linked(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def scan_paths(root: Path) -> tuple[list[tuple], list[str]]:
    """Collect lightweight stats, collapsing each GDB to one logical entry."""
    entries = []
    errors = []
    for current, dirs, files in os.walk(root, onerror=lambda error: errors.append(str(error))):
        current = Path(current)
        for name in dirs[:]:
            path = current / name
            if linked(path):
                dirs.remove(name)
                errors.append(f"Skipped linked directory {path}")
            elif path.suffix.lower() == ".gdb":
                dirs.remove(name)
                try:
                    stats = [
                        (child.relative_to(path).as_posix(), child.stat())
                        for child in path.iterdir() if not linked(child) and child.is_file()
                    ]
                    digest = hashlib.sha256()
                    for member, stat in sorted(stats):
                        digest.update(f"{member}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
                    entries.append((
                        path, sum(stat.st_size for _, stat in stats),
                        max((stat.st_mtime_ns for _, stat in stats), default=path.stat().st_mtime_ns),
                        len(stats), digest.hexdigest(),
                    ))
                except OSError as exc:
                    errors.append(str(exc))
        for name in files:
            path = current / name
            if linked(path):
                errors.append(f"Skipped linked file {path}")
                continue
            try:
                stat = path.stat()
                entries.append((path, stat.st_size, stat.st_mtime_ns, 1, ""))
            except OSError as exc:
                errors.append(str(exc))
                entries.append((path, None, None, 1, str(exc)))
    return sorted(entries), sorted(errors)


def fingerprint(root: Path, entries: list[tuple], errors: list[str]) -> str:
    digest = hashlib.sha256(str(root).encode())
    for path, size, mtime, members, extra in entries:
        digest.update(f"{path.relative_to(root).as_posix()}\0{size}\0{mtime}\0{members}\0{extra}\n".encode())
    for error in errors:
        digest.update(error.encode())
    return digest.hexdigest()


def category(path: Path, relative: str, kind: str) -> str:
    name = path.name.lower()
    if any(part in {"incomplete", "partial"} for part in relative.lower().split("/")) or any(
        marker in name for marker in (".part", ".incomplete", ".crdownload", ".download")
    ):
        return "incomplete"
    if any(token in name for token in ("sha256", "checksum", "manifest", "provenance", "integrity", "summary.json")):
        return "provenance"
    if kind in {"md", "pdf", "html"} or any(word in name for word in ("readme", "license", "licence", "citation")):
        return "documentation"
    if kind in {"gdb", "shp", "gpkg"} or "/graph/" in f"/{relative.lower()}" or "graph.npz" == name:
        return "structure"
    if kind in {"zip", "tar"}:
        return "archive"
    if any(word in relative.lower() for word in ("metadata", "coordinates", "tariff", "catalog", "streamgages", ".xml")):
        return "metadata"
    if kind in {"csv", "tsv", "txt", "rdb", "npz", "npy", "parquet"}:
        return "observations"
    return "other"


def acquisition_provenance(settings: dict) -> dict[str, dict]:
    manifest = Path(settings["datasets_root"]) / "acquisition" / "download_manifest.csv"
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        return {
            str(Path(row["local_path"]).resolve()): {
                "manifest": str(manifest), "source": row.get("source_url"),
                "download_time": row.get("download_time"), "checksum": row.get("checksum"),
            }
            for row in csv.DictReader(handle) if row.get("local_path")
        }


def checksum_entries(root: Path) -> dict[str, str]:
    expected = {}
    for manifest in root.glob("SHA256SUMS*"):
        if not manifest.is_file() or manifest.stat().st_size > 8 * 1024 * 1024:
            continue
        with manifest.open(encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2 and len(parts[0]) == 64 and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
                    expected[parts[1].lstrip("*").removeprefix("./").replace("\\", "/")] = parts[0].lower()
    return expected


def build_target(target: Target, settings: dict, provenance: dict, cached: dict | None = None, progress=None) -> dict:
    root = target.root
    group = {
        "key": target.key, "dataset_name": target.name, "dataset_subset": target.subset,
        "path": str(root), "source": target.source, "primary_file": str(target.primary) if target.primary else None,
        "files": [], "profiles": {}, "acquisition_evidence": [], "warnings": [],
    }
    if not root.is_dir():
        return {**group, "status": "DATASET_NOT_FOUND", "physical_file_count": 0}
    entries, warnings = scan_paths(root)
    current_signature = fingerprint(root, entries, warnings)
    settings_key = {field: settings.get(field) for field in PROFILE_SETTINGS}
    target_provenance = {
        path.relative_to(root).as_posix(): provenance[str(path)]
        for path, *_ in entries if str(path) in provenance
    }
    if (
        cached and cached.get("fingerprint") == current_signature
        and cached.get("profile_settings") == settings_key
        and cached.get("primary_file") == group["primary_file"]
        and cached.get("source") == target.source
        and cached.get("manifest_entries") == target_provenance
    ):
        return {**cached, "cache_reused": True}

    path_names = defaultdict(list)
    for path, size, *_ in entries:
        path_names[path.name.lower(), size].append(path)
    expected = checksum_entries(root)
    profile_counts: Counter = Counter()
    records = group["files"]
    profiles = group["profiles"]
    for index, (path, size, mtime, members, extra) in enumerate(entries, 1):
        if progress is not None and index % 1000 == 0:
            progress(f"  {target.key}: inspecting entry {index}/{len(entries)}")
        relative = path.relative_to(root).as_posix()
        kind = file_format(path)
        role = category(path, relative, kind)
        notes = []
        readable = "PRESENT"
        integrity = "UNVERIFIED"
        duplicate = len(path_names[path.name.lower(), size]) > 1
        if duplicate:
            notes.append("Same basename and size candidate")
        if size is not None and size >= settings["large_file_bytes"]:
            notes.append("Large file")
        declared = expected.get(relative)
        record_provenance = target_provenance.get(relative, {})
        manifest_hash = record_provenance.get("checksum") or ""
        if not declared and manifest_hash.startswith("sha256:") and len(manifest_hash) == 71:
            declared = manifest_hash[7:].lower()
        actual = None
        try:
            if size is None:
                raise OSError(extra)
            if size == 0:
                integrity = "EMPTY"
            if role == "incomplete":
                integrity = "INCOMPLETE"
            use_sample = profile_counts[role, kind] < settings["profiles_per_category"] or path == target.primary
            if path.is_file():
                with path.open("rb") as handle:
                    if kind == "pdf" and not handle.read(8).startswith(b"%PDF"):
                        raise ValueError("PDF signature missing")
            profile = {}
            if size and role != "incomplete":
                if kind in CONTAINERS and (kind not in {"gz", "gzip"} or use_sample or settings["checksums"]):
                    profile = container_profile(path, kind, settings["checksums"], settings["gis"])
                    integrity = "STRUCTURE_CHECKED" if profile.get("status") not in {
                        "DEPENDENCY_MISSING", "UNVERIFIED",
                    } else "UNVERIFIED"
                    if kind == "zip" and any(
                        archive_duplicate(root, path, member)
                        for member in profile.get("member_examples", [])
                    ):
                        duplicate = True
                        notes.append("Archive member and extracted representation candidate")
                if settings["checksums"] and path.is_file():
                    actual = sha256(path)
                    if declared:
                        integrity = "CHECKSUM_MATCH" if actual == declared else "CHECKSUM_MISMATCH"
                if use_sample:
                    profile_counts[role, kind] += 1
                    if (kind in TABLES or path.name.endswith(".csv.gz")) and role != "documentation":
                        try:
                            profile.update(table_profile(path, settings["sample_rows"]))
                        except (ValueError, csv.Error, OSError) as exc:
                            profile["table_error"] = str(exc)
                    elif kind in {"json", "geojson"} and size <= settings["max_metadata_bytes"]:
                        document = read_json(path, settings["max_metadata_bytes"])
                        profile = {
                            "scope": "complete JSON document",
                            "top_level_keys": list(document) if isinstance(document, dict) else None,
                            "shape_count": len(document) if isinstance(document, (list, dict)) else None,
                        }
                    elif kind == "jsonl":
                        with path.open(encoding="utf-8-sig") as handle:
                            first = handle.readline(256 * 1024)
                        record = json.loads(first)
                        profile = {"scope": "first JSONL record",
                                   "keys": list(record) if isinstance(record, dict) else None}
                    elif kind in {"xls", "xlsx"}:
                        try:
                            import pandas as pd
                            with pd.ExcelFile(path) as workbook:
                                profile["worksheet_names"] = workbook.sheet_names
                                table = workbook.parse(workbook.sheet_names[0], nrows=settings["sample_rows"])
                                profile["worksheet_columns"] = list(map(str, table.columns))
                                profile["worksheet_sample"] = table.astype(str).to_dict(orient="records")
                        except ImportError as exc:
                            profile.update(status="DEPENDENCY_MISSING", reason=str(exc))
            if size and role == "incomplete" and kind in CONTAINERS:
                try:
                    container_profile(path, kind, False, False)
                except Exception as exc:
                    notes.append(f"Archive structure check failed: {type(exc).__name__}: {exc}")
            if profile:
                profiles[relative] = profile
                if profile.get("status") == "DEPENDENCY_MISSING":
                    readable = "DEPENDENCY_MISSING"
        except Exception as exc:
            readable = "UNREADABLE"
            integrity = "INCOMPLETE" if role == "incomplete" else "FAILED"
            notes.append(f"{type(exc).__name__}: {exc}")
        records.append(dict(zip(FILE_FIELDS, (
            target.name, target.subset, relative, path.name, path.suffix.lower(), size,
            datetime.fromtimestamp(mtime / 1e9, timezone.utc).isoformat() if mtime is not None else None,
            role, readable, integrity, duplicate, " | ".join(notes), actual, declared,
        )), physical_members=members))
    counts = Counter(row["integrity_status"] for row in records)
    bad = counts["EMPTY"] + counts["INCOMPLETE"] + counts["FAILED"] + counts["CHECKSUM_MISMATCH"]
    return {
        **group, "status": "PARTIAL" if bad or warnings else "PRESENT",
        "fingerprint": current_signature, "cache_reused": False, "profile_settings": settings_key,
        "physical_file_count": sum(entry[3] for entry in entries),
        "acquisition_evidence": list({item["manifest"] for item in target_provenance.values()}),
        "manifest_entries": target_provenance, "warnings": warnings,
    }


def archive_duplicate(root: Path, path: Path, member: str) -> bool:
    if member.endswith("/"):
        return False
    # Compare names inside the bounded set of local extraction locations.
    name = Path(member.replace("\\", "/")).name
    roots = (path.parent / "extracted", path.parent / "partitioned_csv", root / "raw" / "extracted")
    parts = [part for part in member.replace("\\", "/").split("/") if part not in {"", ".", ".."}]
    return bool(name and any(
        (directory / name).is_file() or (directory.joinpath(*parts)).is_file()
        for directory in roots
    ))
