"""Configuration and filesystem boundaries for audit runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..utils import PROJECT_ROOT


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "data_audit.json"
USGS_SUBSETS = ("allegheny_0501", "upper_ohio_0503")
KNOWN_DATASETS = {
    "evoxxltraffic", "uci_electricity", "london_smart_meters", "hzmb", *USGS_SUBSETS,
}


@dataclass(frozen=True)
class Target:
    key: str
    root: Path
    source: str | None = None
    primary: Path | None = None

    @property
    def name(self) -> str:
        return "usgs_nhdplus" if self.key in USGS_SUBSETS else self.key

    @property
    def subset(self) -> str:
        return self.key if self.key in USGS_SUBSETS else ""


def resolve_from(base: Path, value: str | Path) -> Path:
    return (base / value).resolve()


def load_settings(path: Path) -> dict:
    defaults = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    path = path.resolve()
    overrides = json.loads(path.read_text(encoding="utf-8"))
    settings = {**defaults, **overrides}
    if path != DEFAULT_CONFIG and "project_root" not in overrides:
        settings["project_root"] = str(PROJECT_ROOT)
    project = resolve_from(path.parent, settings["project_root"])
    if project != PROJECT_ROOT:
        raise ValueError(f"project_root must resolve to the preprocessing project at {PROJECT_ROOT}")
    settings["project_root"] = str(project)
    settings["datasets_root"] = str(resolve_from(project, settings["datasets_root"]))
    for field in (
        "sample_rows", "profiles_per_category", "large_file_bytes", "max_metadata_bytes",
        "max_array_bytes", "max_records", "chunk_rows", "london_sample_files",
    ):
        value = settings[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if settings["mode"] not in {"quick", "detailed"}:
        raise ValueError("mode must be quick or detailed")
    return settings


def select_targets(settings: dict, selected: list[str] | None) -> list[Target]:
    root = Path(settings["datasets_root"])
    entries = settings["datasets"]
    unknown = set(entries) - KNOWN_DATASETS
    if unknown:
        raise ValueError(f"Unsupported dataset configuration: {sorted(unknown)}")
    keys = {key for key, entry in entries.items() if entry.get("enabled", True)}
    if selected:
        requested = set(selected)
        if "usgs_nhdplus" in requested:
            requested.discard("usgs_nhdplus")
            requested.update(key for key in USGS_SUBSETS if key in keys)
        if not requested <= keys:
            raise ValueError(f"Dataset missing from enabled configuration: {sorted(requested - keys)}")
        keys &= requested
    targets = []
    for key, entry in entries.items():
        if key not in keys:
            continue
        directory = resolve_from(root, entry["path"])
        primary = None
        if key == "hzmb":
            configured = settings.get("hzmb_data_path")
            if configured:
                primary = resolve_from(PROJECT_ROOT, configured)
                if not primary.is_relative_to(directory):
                    directory = primary.parent
            else:
                candidates = [directory / "aligned_absolute_wide_deduplicated.csv",
                              directory / "aligned_absolute_wide.csv"]
                candidates.extend(resolve_from(root, name) for name in settings["hzmb_candidates"])
                primary = next((path for path in candidates if path.is_file()), candidates[0])
                if not primary.is_relative_to(directory):
                    directory = primary.parent
        targets.append(Target(key, directory, entry.get("source"), primary))
    if not targets:
        raise ValueError("No datasets selected")
    return targets


def output_path(value: str | Path, settings: dict, targets: list[Target]) -> Path:
    path = resolve_from(PROJECT_ROOT, value)
    if path == PROJECT_ROOT or not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("Audit output must be below the preprocessing project")
    protected = [
        PROJECT_ROOT / "processed", PROJECT_ROOT / "processed_rebuild", PROJECT_ROOT / ".git",
        Path(settings["datasets_root"]), *(target.root for target in targets),
    ]
    if any(path.is_relative_to(parent.resolve()) for parent in protected):
        raise ValueError(f"Audit output overlaps a protected data or repository path: {path}")
    return path
