"""Run the read-only data inventory or the graph-learning readiness audit."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
import warnings as python_warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .data_audit.config import DEFAULT_CONFIG, load_settings, output_path, select_targets
from .data_audit.inventory import SCHEMA_VERSION, acquisition_provenance, build_target
from .data_audit.readers import sha256
from .data_audit.readiness import audit_target
from .data_audit.reporting import atomic_write, json_text, write_inventory, write_readiness


def environment_info() -> dict:
    packages = {}
    for name in ("numpy", "pandas", "openpyxl", "xlrd", "pyarrow", "pyogrio", "GDAL"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "packages": packages}


def load_cache(path: Path | None, log) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        # A local cache contains headers, summary records and file metadata.
        if path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError("cache exceeds the 128 MiB loading budget")
        cache = json.loads(path.read_text(encoding="utf-8"))
        if cache.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("inventory cache schema mismatch")
        log(f"Checking inventory cache {path}")
        return {entry["key"]: entry for entry in cache["datasets"]}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        log(f"Inventory cache ignored: {exc}")
        return {}


@contextmanager
def publish_run(base: Path, stage_dirs: dict[str, Path], overwrite: bool):
    """Serialize writers and publish the manifest only after the reports."""
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".audit-writing"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f"Audit output is locked for publication: {base}") from exc
    try:
        manifest = base / "run_manifest.json"
        if not overwrite and (
            manifest.exists() or any(path.is_dir() and any(path.iterdir()) for path in stage_dirs.values())
        ):
            raise ValueError("Audit output already exists. Choose another run directory or pass --overwrite.")
        manifest.unlink(missing_ok=True)
        yield manifest
    finally:
        lock.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("inventory", "readiness", "all"), default="all")
    parser.add_argument("--mode", choices=("quick", "detailed"))
    parser.add_argument("--dataset", action="append", help="Dataset key or usgs_nhdplus. Repeat to select multiple.")
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument("--inventory-file", type=Path, help="Inventory JSON cache to reuse when fingerprints match.")
    cache_options.add_argument("--refresh-inventory", action="store_true", help="Inspect current files without loading an inventory cache.")
    parser.add_argument("--output-dir", type=Path, help="Audit output directory (default: configured directory / mode).")
    parser.add_argument("--max-records", type=int, help="Override the per-dataset detailed record budget.")
    parser.add_argument("--checksums", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gis", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--overwrite", action=argparse.BooleanOptionalAction, default=None,
        help="Replace reports in the selected directory (default: enabled).",
    )
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        settings = load_settings(args.config)
        for field in ("mode", "max_records", "checksums", "gis", "overwrite"):
            override = getattr(args, field)
            if override is not None:
                settings[field] = override
        if settings["max_records"] < 1:
            raise ValueError("--max-records must be positive")
        targets = select_targets(settings, args.dataset)
        mode = settings["mode"]
        default_run = Path(settings["output_dir"]) / mode
        base = output_path(args.output_dir or default_run, settings, targets)
        stage_dirs = {
            stage: output_path(base / stage, settings, targets)
            for stage in ("inventory", "readiness") if args.stage in ("all", stage)
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    messages = []

    def log(message):
        print(message, flush=True)
        messages.append(message)

    env = environment_info()
    settings["_profile_dependencies"] = env["packages"]
    settings["resolved_output_path"] = str(base)
    settings["config_file"] = str(args.config.resolve())
    cache_path = args.inventory_file
    if cache_path is None and not args.refresh_inventory:
        local_inventory = base / "inventory" / "dataset_inventory.json"
        cache_path = local_inventory if local_inventory.is_file() else None
        if cache_path is None and args.stage == "readiness":
            default_inventory = output_path(default_run, settings, targets) / "inventory" / "dataset_inventory.json"
            if default_inventory.is_file():
                cache_path = default_inventory
            else:
                # Reuse inventory from runs created before fixed paths.
                parent = output_path(settings["output_dir"], settings, targets)
                matching = sorted(parent.glob(f"{mode}_*/inventory/dataset_inventory.json"), reverse=True)
                cache_path = matching[0] if matching else None
    cached = load_cache(cache_path, log)
    warnings, errors = [], []
    try:
        provenance = acquisition_provenance(settings)
    except (OSError, ValueError, KeyError) as exc:
        provenance = {}
        warnings.append(f"Acquisition manifest could not be read: {exc}")
    groups = []
    for target in targets:
        log(f"Inventory {target.key}: {target.root}")
        with python_warnings.catch_warnings(record=True) as caught:
            group = build_target(target, settings, provenance, cached.get(target.key), progress=log)
        warnings.extend(f"{target.key}: {warning.message}" for warning in caught)
        warnings.extend(group["warnings"])
        groups.append(group)
        log(f"  {group['status']} with {len(group['files'])} logical entries; reused={group.get('cache_reused', False)}")
    inventory = {"schema_version": SCHEMA_VERSION, "mode": mode, "datasets": groups}
    results = []
    if "readiness" in stage_dirs:
        for target, group in zip(targets, groups):
            log(f"Readiness {target.key} ({mode})")
            with python_warnings.catch_warnings(record=True) as caught:
                result = audit_target(target, group, settings)
            warnings.extend(f"{target.key}: {warning.message}" for warning in caught)
            results.append(result)
            errors.extend(f"{target.key}: {error}" for error in result["errors"])
            warnings.extend(f"{target.key}: {warning}" for warning in result["warnings"])
            log("  " + " / ".join(result[key] for key in (
                "mts_forecasting_readiness", "graph_learning_readiness", "growing_graph_forecasting_readiness",
            )))
    status = "COMPLETED_WITH_FINDINGS" if errors or warnings or any(g["status"] != "PRESENT" for g in groups) else "COMPLETED"
    try:
        with publish_run(base, stage_dirs, settings["overwrite"]) as manifest_path:
            outputs = []
            if "inventory" in stage_dirs:
                outputs.extend(write_inventory(stage_dirs["inventory"], inventory))
            if "readiness" in stage_dirs:
                outputs.extend(write_readiness(stage_dirs["readiness"], {"mode": mode, "datasets": results}))

            elapsed = time.monotonic() - started
            complete = f"{status} in {elapsed:.1f}s. Reports at {base}"
            for name, content in {
                "run.log": "\n".join([*messages, complete, *warnings, *errors]) + "\n",
                "environment.json": json_text(env),
                "configuration_snapshot.json": json_text(settings),
            }.items():
                path = base / name
                atomic_write(path, content)
                outputs.append(path)
            manifest = {
                "status": status, "stage": args.stage, "mode": mode, "utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(elapsed, 3), "datasets": [target.key for target in targets],
                "inventory_cache": str(cache_path) if cache_path else None,
                "inventory_fingerprints": {group["key"]: group.get("fingerprint") for group in groups},
                "inventory_reused": [group["key"] for group in groups if group.get("cache_reused", False)],
                "warnings": warnings, "errors": errors,
                "outputs": [
                    {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
                    for path in outputs
                ],
            }
            atomic_write(manifest_path, json_text(manifest))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(complete, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
