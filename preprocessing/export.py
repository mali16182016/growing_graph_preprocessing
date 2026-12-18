"""Serialize one canonical grid without filtering the roster."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .anchors import write_anchors


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()}


def scale(values, end):
    # Merge per-slot population moments in chronological order.
    mass = 0
    mean = m2 = 0.0
    for row in values[:end]:
        x = row[np.isfinite(row)]
        n = len(x)
        if n:
            delta = x.mean() - mean
            m2 += np.sum((x - x.mean()) ** 2) + delta * delta * mass * n / (mass + n)
            mean += delta * n / (mass + n)
            mass += n
    if not mass or m2 <= 0:
        raise ValueError("Missing or degenerate A scale")
    return dict(mean=float(mean), sd=float(np.sqrt(m2 / mass)))


def publish(output, name, config, frame, known, source_dir):
    if frame.empty or frame.columns.has_duplicates or frame.index.has_duplicates:
        raise ValueError("Empty grid or duplicate keys")
    frame = frame.sort_index(axis=1)
    ids = frame.columns.tolist()
    values = np.ascontiguousarray(frame.to_numpy(), dtype=np.float64)
    mask = np.isfinite(values)
    if np.isinf(values).any():
        raise ValueError("Infinite observation")
    spec = config.copy()
    spec.pop("prior")
    spec["dev_end_idx"] = spec["bounds"][3]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        folder = Path(temp) / name
        prior = folder / "optional_prior_meta"
        prior.mkdir(parents=True)
        np.save(folder / "values.npy", values)
        np.save(folder / "mask.npy", mask)
        np.save(folder / "timestamps.npy", np.array([t.isoformat() for t in frame.index]))
        write(folder / "ids.json", ids)
        write(folder / "known_before.json", known)
        write(folder / "scaler_a.json", scale(values, spec["bounds"][1]))
        stats = write_anchors(folder / "anchors_dev.csv", mask, ids, known, spec)
        from .priors import build_prior
        result = build_prior(name, source_dir, ids, config)
        result["description"]["ids_sha256"] = digest(folder / "ids.json")
        write(prior / "description.json", result["description"])
        if "edges" in result:
            np.savez(prior / "edges.npz", **result["edges"])
            write(prior / "node_prior_attrs.json", result["attrs"])
        write(folder / "dataset_meta.json", dict(spec, T=len(values), N=len(ids),
                                                 split_stats=stats, sha256=manifest(folder)))
        folder.rename(output / name)
    print(name, values.shape, flush=True)
