"""Offline verification of published bytes and frozen data policies."""
import csv
import numpy as np

from .priors import RULE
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
    prior = folder / "optional_prior_meta"
    description = load(prior / "description.json")
    ids = load(folder / "ids.json")
    if (description["ids_sha256"] != digest(folder / "ids.json") or
            description["node_count"] != len(ids) or len(ids) != meta["N"] or
            description["not_used_in_main_v2_selector"] is not True or
            description["online_induced_subgraph_rule"] != RULE):
        raise ValueError("Prior alignment or visibility mismatch")
    if (type(description["has_physical_prior"]) is not bool
            or description["mapped_node_count"] + description["unmapped_node_count"] != len(ids)):
        raise ValueError("Invalid prior coverage")
    if not description["has_physical_prior"] and (
            description["prior_kind"] != "none" or description["channels"] or description["directed"] is not None
            or description["mapped_node_count"] or description["edge_counts"] != dict(total=0, by_channel={})):
        raise ValueError("Unexpected topology")
    with (folder / "anchors_dev.csv").open(encoding="utf8") as stream:
        if any(row["fold"] not in list("ABC") or int(row["t"]) + meta["H"] >= meta["dev_end_idx"]
               for row in csv.DictReader(stream)):
            raise ValueError("Forbidden anchor")
    extra = set()
    if description["has_physical_prior"]:
        if config["prior_kind"] == "none" or description["directed"] is not (name == "usgs_nhdplus"):
            raise ValueError("Unexpected prior direction or kind")
        attrs = load(prior / "node_prior_attrs.json")
        if ([r["id"] for r in attrs] != ids or sum(r["mapped"] for r in attrs) != description["mapped_node_count"]
                or description["prior_kind"] != config["prior_kind"]):
            raise ValueError("Prior attributes mismatch")
        with np.load(prior / "edges.npz", allow_pickle=False) as data:
            validate_edges(data, description)
        extra = {"optional_prior_meta/edges.npz", "optional_prior_meta/node_prior_attrs.json"}
    if set(entries) != extra | {"values.npy", "mask.npy", "ids.json", "timestamps.npy", "known_before.json",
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
    return dict(version=2, status="DEV_READY_D_EMBARGOED", exp2_authorized=True,
                optional_prior_schema=dict(version=1, path="optional_prior_meta/", not_used_in_main_v2_selector=True),
                d_split_embargo=True, exp2_allowed_splits=list("ABC"), datasets=datasets, sha256=hashes)


def verify(output, required):
    protocol = load(output / "protocol.json")
    names = set(protocol["datasets"])
    if not set(required) <= names <= set(READERS):
        raise ValueError("Unexpected or missing dataset")
    if {p.name for p in output.iterdir()} != names | {"protocol.json"}:
        raise ValueError("Incomplete or unexpected output")
    if protocol["exp2_authorized"] is not True or protocol["d_split_embargo"] is not True:
        raise ValueError("Authorization mismatch")
    if any(spec["d_split_embargo"] is not True for spec in protocol["datasets"].values()):
        raise ValueError("Dataset embargo mismatch")
    if protocol != contract(output, sorted(names)):
        raise ValueError("Protocol mismatch")
    print("Verified:", ", ".join(sorted(names)))


def validate_edges(data, description):
    ij, w, c, names = (data[k] for k in ("edge_index", "edge_weight", "edge_channel", "channel_names"))
    n, counts = description["node_count"], description["edge_counts"]
    e = counts["total"]
    if (ij.dtype != np.int64 or c.dtype != np.int64 or w.dtype != np.float64 or names.dtype.kind != "U"
            or ij.shape != (2, e) or w.shape != (e,) or c.shape != (e,) or names.ndim != 1
            or names.tolist() != description["channels"] or not np.isfinite(w).all() or (w < 0).any()
            or (ij < 0).any() or (ij >= n).any() or (c < 0).any() or (c >= len(names)).any()
            or dict(zip(names, np.bincount(c, minlength=len(names)))) != counts["by_channel"]
            or not np.array_equal(np.lexsort((ij[1], ij[0], c)), np.arange(e))):
        raise ValueError("Invalid prior COO")
