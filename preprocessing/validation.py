"""Offline verification of published bytes and frozen data policies."""
from .export import digest, load, manifest
from .pipeline import READERS, settings


def inspect_dataset(folder):
    name = folder.name
    config = settings(name)
    config.pop("prior")
    config["dev_end_idx"] = config["bounds"][3]
    meta = load(folder / "dataset_meta.json")
    if any(meta.get(k) != v for k, v in config.items()):
        raise ValueError(f"Dataset policy mismatch: {name}")
    if meta["d_split_embargo"] is not True or "D" in meta["allowed_splits_exp2"]:
        raise ValueError("D embargo violation")
    entries = dict(meta["sha256"])
    entries["dataset_meta.json"] = digest(folder / "dataset_meta.json")
    if set(entries) != {"values.npy", "mask.npy", "ids.json", "timestamps.npy", "known_before.json",
                        "scaler_a.json", "anchors_dev.csv", "optional_prior_meta/description.json",
                        "dataset_meta.json"} or entries != manifest(folder):
        raise ValueError(f"Dataset contents changed: {name}")
    config.pop("exposure_summary")
    return config, entries


def contract(output, names):
    datasets, hashes = {}, {}
    for name in names:
        config, entries = inspect_dataset(output / name)
        datasets[name] = config
        hashes.update({f"{name}/{key}": value for key, value in entries.items()})
    return dict(version=2, status="BLOCKED_PENDING_REMEDIATION", exp2_authorized=False,
                d_split_embargo=True, exp2_allowed_splits=list("ABC"), datasets=datasets, sha256=hashes)


def verify(output, required):
    protocol = load(output / "protocol.json")
    names = set(protocol["datasets"])
    if not set(required) <= names <= set(READERS):
        raise ValueError("Unexpected or missing dataset")
    if {p.name for p in output.iterdir()} != names | {"protocol.json"}:
        raise ValueError("Incomplete or unexpected output")
    if protocol != contract(output, sorted(names)):
        raise ValueError("Protocol mismatch")
    print("Verified:", ", ".join(sorted(names)))
