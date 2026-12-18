"""Read-only checks for the raw files consumed by each reader."""
import re

from .export import digest, load
from .pipeline import ROOT

MANIFEST = ROOT / "configs" / "raw_manifest.json"
PATTERNS = {
    "london_smart_meters": ("raw/**/*.csv",),
    "usgs_nhdplus": ("*/station_metadata/*inventory.csv", "*/streamflow/*/*", "*/hydrography/extracted/*.gdb/*"),
    "hzmb": ("aligned_absolute_wide_deduplicated.csv",),
    "uci_electricity": ("**/LD2011_2014.txt",),
    "evoxxltraffic": ("full_year/catalog.json", "coordinates/coordinates_PEMS03.csv.gz", "caches/pems03/202[1-5]/data.npz"),
}


def check_inputs(source, names, strict=False):
    """Compare exact relative path sets and sizes before optionally reading file contents."""
    baseline = load(MANIFEST)
    pending = []
    errors = []
    for name in names:
        root = source / name
        expected = baseline.get(name)
        if not expected:
            raise ValueError(f"Missing input baseline for {name}")
        found = {p.relative_to(root).as_posix(): p for pattern in PATTERNS[name]
                 for p in root.glob(pattern) if p.is_file()}
        for key in sorted(expected.keys() - found.keys()):
            errors.append(f"missing: {name}/{key}")
        for key in sorted(found.keys() - expected.keys()):
            errors.append(f"unexpected: {name}/{key}")
        for key in sorted(found.keys() & expected.keys()):
            entry = expected[key]
            if not re.fullmatch("[0-9a-f]{64}", entry.get("sha256", "")):
                raise ValueError(f"Invalid reference hash: {name}/{key}")
            size = found[key].stat().st_size
            if size != entry["bytes"]:
                errors.append(f"size: {name}/{key} expected {entry['bytes']}, got {size}")
            pending.append((found[key], entry["sha256"]))
    if not errors and strict:
        for path, expected_hash in pending:
            if digest(path) != expected_hash:
                errors.append(f"SHA-256: {path.relative_to(source).as_posix()}")
    if errors:
        raise ValueError(f"Raw input mismatch ({len(errors)})\n" + "\n".join(errors[:10]))
    mode = "paths, sizes, SHA-256" if strict else "paths, sizes"
    print(f"Raw inputs verified ({mode}): {len(pending)} files")
