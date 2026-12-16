from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_ROOT = Path(r"E:\Projects_Python\immersed_tunnel\datasets")
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "processed"


def load_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or PROJECT_ROOT / "configs" / "preprocessing.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def assign_arrival_groups(arrival_idx: np.ndarray) -> np.ndarray:
    """Assign contiguous, tie-safe arrival cohorts as evenly as data permit.

    Split points minimize squared node-count imbalance, rather than dividing the
    number of unique timestamps. An exact tied arrival cohort is never split.
    """
    arrival_idx = np.asarray(arrival_idx, dtype=np.int64)
    unique_arrivals, counts = np.unique(arrival_idx, return_counts=True)
    if unique_arrivals.size < 3:
        raise ValueError(
            "At least three distinct arrival times are required for early/mid/late evaluation"
        )
    prefix = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    target = arrival_idx.size / 3.0
    best: tuple[float, int, int] | None = None
    for first_end in range(1, unique_arrivals.size - 1):
        for second_end in range(first_end + 1, unique_arrivals.size):
            sizes = (
                int(prefix[first_end]),
                int(prefix[second_end] - prefix[first_end]),
                int(prefix[-1] - prefix[second_end]),
            )
            cost = float(sum((size - target) ** 2 for size in sizes))
            candidate = (cost, first_end, second_end)
            if best is None or candidate < best:
                best = candidate
    assert best is not None
    _, first_end, second_end = best
    labels = np.empty(arrival_idx.size, dtype="<U5")
    arrival_cohorts = (
        unique_arrivals[:first_end],
        unique_arrivals[first_end:second_end],
        unique_arrivals[second_end:],
    )
    for label, cohort in zip(("early", "mid", "late"), arrival_cohorts):
        labels[np.isin(arrival_idx, cohort)] = label
    return labels


def assign_history_groups(
    arrival_idx: np.ndarray,
    valid_lengths: np.ndarray | None = None,
) -> np.ndarray:
    """Assign node-balanced early/mid/late history groups.

    The evaluation group is ranked primarily by valid history length (long to
    short) and secondarily by arrival time. True, tie-preserving arrival cohorts
    are emitted separately by :func:`assign_arrival_groups`.
    """
    arrivals = np.asarray(arrival_idx, dtype=np.int64)
    lengths = -arrivals if valid_lengths is None else np.asarray(valid_lengths, dtype=np.int64)
    if arrivals.shape != lengths.shape or arrivals.ndim != 1:
        raise ValueError("arrival_idx and valid_lengths must be aligned 1-D arrays")
    # lexsort uses the last key as primary: descending length, then earlier arrival,
    # then stable node index for deterministic handling of exact ties.
    order = np.lexsort((np.arange(arrivals.size), arrivals, -lengths))
    labels = np.empty(arrivals.size, dtype="<U5")
    for label, indices in zip(("early", "mid", "late"), np.array_split(order, 3)):
        labels[indices] = label
    return labels


def first_valid_indices(mask: np.ndarray) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != 2:
        raise ValueError("mask must have shape (T, N)")
    has_valid = mask_bool.any(axis=0)
    result = np.full(mask_bool.shape[1], -1, dtype=np.int64)
    result[has_valid] = np.argmax(mask_bool[:, has_valid], axis=0)
    return result


def chronological_splits(
    total_steps: int,
    arrival_idx: np.ndarray,
    lookback: int,
    horizon: int,
    ratios: Iterable[float] = (0.7, 0.1, 0.2),
    *,
    evaluation_gap_steps: int = 0,
) -> dict[str, int]:
    train_ratio, val_ratio, test_ratio = [float(value) for value in ratios]
    if min(train_ratio, val_ratio, test_ratio) <= 0 or not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("split ratios must be positive and sum to 1")
    if lookback <= 0 or horizon <= 0:
        raise ValueError("lookback and horizon must be positive")
    if evaluation_gap_steps < 0:
        raise ValueError("evaluation_gap_steps must be nonnegative")
    train_end = int(total_steps * train_ratio)
    test_start = int(total_steps * (train_ratio + val_ratio))
    required_test_start = int(np.max(arrival_idx)) + int(lookback) + int(horizon)
    if test_start < required_test_start:
        test_start = required_test_start
    if test_start + horizon > total_steps:
        raise ValueError(
            f"Insufficient unified forecast tail: T={total_steps}, test_start={test_start}, H={horizon}"
        )
    if train_end >= test_start:
        train_end = max(lookback + horizon, test_start - max(horizon * 4, 1))
    if train_end < lookback + horizon or test_start - train_end < horizon:
        raise ValueError("Both train and validation splits must admit a complete prediction window")
    splits = {"train_end": train_end, "val_end": test_start, "test_start": test_start, "test_end": total_steps}
    if evaluation_gap_steps:
        splits["val_start"] = train_end + evaluation_gap_steps
        splits["test_start"] += evaluation_gap_steps
        if min(splits["val_end"] - splits["val_start"], total_steps - splits["test_start"]) < horizon:
            raise ValueError("The evaluation gap leaves too few complete validation or test targets")
    return splits


def train_only_scaler(values: np.ndarray, mask: np.ndarray, train_end: int) -> dict[str, np.ndarray]:
    """Fit one leakage-safe z-score scaler per node on training observations."""
    node_count = values.shape[1]
    means = np.zeros(node_count, dtype=np.float64)
    stds = np.ones(node_count, dtype=np.float64)
    counts = np.zeros(node_count, dtype=np.int64)
    for node in range(node_count):
        node_mask = np.asarray(mask[:train_end, node], dtype=bool)
        valid = np.asarray(values[:train_end, node], dtype=np.float64)[node_mask]
        counts[node] = valid.size
        if valid.size:
            means[node] = float(valid.mean())
            node_std = float(valid.std())
            stds[node] = node_std if np.isfinite(node_std) and node_std >= 1e-8 else 1.0
    return {"mean": means, "std": stds, "valid_train_observations": counts}


def make_node_meta(
    node_ids: list[str],
    timestamps: np.ndarray,
    mask: np.ndarray,
    extra: pd.DataFrame | None = None,
) -> pd.DataFrame:
    arrivals = first_valid_indices(mask)
    if np.any(arrivals < 0):
        bad = [node_ids[i] for i in np.flatnonzero(arrivals < 0)[:10]]
        raise ValueError(f"Selected nodes without valid observations: {bad}")
    valid_lengths = mask.astype(bool).sum(axis=0).astype(np.int64)
    missing_rates: list[float] = []
    for node, arrival in enumerate(arrivals):
        denominator = mask.shape[0] - int(arrival)
        missing_rates.append(1.0 - float(valid_lengths[node]) / denominator)
    meta = pd.DataFrame(
        {
            "node_id": [str(value) for value in node_ids],
            "arrival_idx": arrivals,
            "arrival_time": timestamps[arrivals].astype(str),
            "valid_length": valid_lengths,
            "missing_rate_after_arrival": missing_rates,
            "arrival_group": assign_arrival_groups(arrivals),
            "history_group": assign_history_groups(arrivals, valid_lengths),
        }
    )
    if extra is not None:
        extra_frame = extra.copy().reset_index(drop=True)
        if len(extra_frame) != len(meta):
            raise ValueError("extra node metadata row count does not match node count")
        for column in extra_frame.columns:
            if column == "node_id" or column in meta.columns:
                continue
            meta[column] = extra_frame[column].to_numpy()
    return meta


def save_standard_dataset(
    *,
    dataset_name: str,
    output_dir: Path,
    values: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    node_ids: list[str],
    frequency: str,
    lookback: int,
    horizon: int,
    split_ratios: Iterable[float],
    minimum_test_coverage: float,
    minimum_pretest_valid: int | None,
    minimum_train_valid: int | None,
    prior_adj: sparse.spmatrix | np.ndarray | None,
    prior_type: str | None,
    evaluation_gap_steps: int = 0,
    node_extra: pd.DataFrame | None = None,
    summary_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask)
    timestamps = np.asarray(timestamps, dtype=str)
    if values.ndim != 2 or values.shape != mask.shape:
        raise ValueError("values and mask must share shape (T, N)")
    if timestamps.shape != (values.shape[0],):
        raise ValueError("timestamps must have shape (T,)")
    if len(node_ids) != values.shape[1]:
        raise ValueError("node_ids must have length N")
    if not np.isfinite(values).all():
        raise ValueError("values contains NaN or Inf")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be binary")
    mask = mask.astype(np.uint8, copy=False)
    values = values.copy()
    values[mask == 0] = 0.0
    node_meta = make_node_meta(node_ids, timestamps, mask, node_extra)
    arrivals = node_meta["arrival_idx"].to_numpy(dtype=np.int64)
    for node, arrival in enumerate(arrivals):
        if mask[:arrival, node].any():
            raise AssertionError(f"mask leakage before arrival for node {node_ids[node]}")
    splits = chronological_splits(
        values.shape[0], arrivals, lookback, horizon, split_ratios,
        evaluation_gap_steps=evaluation_gap_steps,
    )
    if int(arrivals.max()) >= splits["test_start"]:
        raise AssertionError("latest node arrival must be strictly earlier than test_start")
    required_pretest = int(minimum_pretest_valid if minimum_pretest_valid is not None else lookback)
    pretest_valid = mask[: splits["test_start"]].sum(axis=0).astype(np.int64)
    if np.any(pretest_valid < required_pretest):
        bad = [node_ids[i] for i in np.flatnonzero(pretest_valid < required_pretest)[:10]]
        raise AssertionError(
            f"nodes lack the required {required_pretest} valid pre-test observations: {bad}"
        )
    test_mask = mask[splits["test_start"] : splits["test_end"]].astype(bool)
    test_coverage = test_mask.mean(axis=0)
    if np.any(test_coverage < minimum_test_coverage):
        bad = [node_ids[i] for i in np.flatnonzero(test_coverage < minimum_test_coverage)[:10]]
        raise AssertionError(
            f"nodes below minimum test coverage {minimum_test_coverage:.3f}: {bad}"
        )
    train_valid = mask[: splits["train_end"]].sum(axis=0).astype(np.int64)
    required_train = int(minimum_train_valid if minimum_train_valid is not None else lookback)
    if np.any(train_valid < required_train):
        bad = [node_ids[i] for i in np.flatnonzero(train_valid < required_train)[:10]]
        raise AssertionError(
            f"nodes lack the required {required_train} valid training observations: {bad}"
        )
    if np.any(arrivals >= splits["train_end"]):
        bad = [node_ids[i] for i in np.flatnonzero(arrivals >= splits["train_end"])[:10]]
        raise AssertionError(f"nodes arriving at/after train_end are not allowed: {bad}")
    scaler = train_only_scaler(values, mask, splits["train_end"])

    matrix = None
    prior_path = output_dir / "prior_adj.npz"
    if prior_adj is not None:
        matrix = sparse.csr_matrix(prior_adj, dtype=np.float32)
        if matrix.shape != (values.shape[1], values.shape[1]):
            raise ValueError("prior_adj must have shape (N, N)")
        if not np.isfinite(matrix.data).all() or np.any(matrix.diagonal() != 0):
            raise ValueError("prior_adj must contain finite weights and a zero diagonal")
    elif prior_path.exists():
        raise ValueError(f"Existing prior found for a no-prior dataset: {prior_path}")

    group_stats: dict[str, Any] = {}
    for group, frame in node_meta.groupby("history_group", sort=False):
        group_stats[str(group)] = {
            "nodes": int(len(frame)),
            "arrival_idx_min": int(frame["arrival_idx"].min()),
            "arrival_idx_median": float(frame["arrival_idx"].median()),
            "arrival_idx_max": int(frame["arrival_idx"].max()),
            "valid_length_min": int(frame["valid_length"].min()),
            "valid_length_median": float(frame["valid_length"].median()),
            "valid_length_max": int(frame["valid_length"].max()),
        }
    early_median = group_stats["early"]["valid_length_median"]
    late_median = group_stats["late"]["valid_length_median"]
    history_gradient = float(early_median - late_median)
    if history_gradient <= 0:
        raise AssertionError(
            f"No positive early-vs-late history gradient: early={early_median}, late={late_median}"
        )
    arrival_group_stats: dict[str, Any] = {}
    for group, frame in node_meta.groupby("arrival_group", sort=False):
        arrival_group_stats[str(group)] = {
            "nodes": int(len(frame)),
            "arrival_idx_min": int(frame["arrival_idx"].min()),
            "arrival_idx_median": float(frame["arrival_idx"].median()),
            "arrival_idx_max": int(frame["arrival_idx"].max()),
        }
    summary: dict[str, Any] = {
        "dataset_name": dataset_name,
        "T": int(values.shape[0]),
        "N": int(values.shape[1]),
        "frequency": frequency,
        "lookback": int(lookback),
        "horizon": int(horizon),
        "max_arrival_idx": int(arrivals.max()),
        "splits": splits,
        "normalization": {
            "method": "per_node_zscore",
            "fit_scope": "per-node training split valid observations only (mask == 1)",
            "valid_train_observations_total": int(scaler["valid_train_observations"].sum()),
            "valid_train_observations_min_per_node": int(scaler["valid_train_observations"].min()),
            "valid_train_observations_median_per_node": float(
                np.median(scaler["valid_train_observations"])
            ),
            "valid_train_observations_max_per_node": int(scaler["valid_train_observations"].max()),
            "scaler_file": "scaler.npz",
        },
        "prior_adj": {
            "available": prior_adj is not None,
            "type": prior_type,
            "file": "prior_adj.npz" if prior_adj is not None else None,
        },
        "history_groups": group_stats,
        "history_group_method": (
            "node-balanced ranking by valid_length descending; arrival_idx is the secondary key"
        ),
        "arrival_groups": arrival_group_stats,
        "arrival_group_method": "three bins over unique arrival times without splitting tied cohorts",
        "history_gradient": {
            "early_valid_length_median_minus_late": history_gradient,
            "requirement_passed": True,
        },
        "eligibility_checks": {
            "minimum_pretest_valid_observations": required_pretest,
            "minimum_train_valid_observations": required_train,
            "minimum_test_coverage": float(minimum_test_coverage),
            "test_coverage_min": float(test_coverage.min()),
            "test_coverage_median": float(np.median(test_coverage)),
            "test_coverage_max": float(test_coverage.max()),
            "pretest_valid_min": int(pretest_valid.min()),
            "train_valid_min": int(train_valid.min()),
        },
        "valid_observations": int(mask.sum()),
        "missing_fraction_total_grid": float(1.0 - mask.mean()),
    }
    if summary_extra:
        summary.update(summary_extra)
    summary_json = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "values.npy", values, allow_pickle=False)
    np.save(output_dir / "mask.npy", mask, allow_pickle=False)
    np.save(output_dir / "timestamps.npy", timestamps, allow_pickle=False)
    node_meta.to_csv(output_dir / "node_meta.csv", index=False)
    np.savez(output_dir / "scaler.npz", **scaler)
    if matrix is not None:
        sparse.save_npz(prior_path, matrix)
    (output_dir / "dataset_summary.json").write_text(
        summary_json, encoding="utf-8"
    )
    return summary


def deterministic_take(items: list[Any], count: int) -> list[Any]:
    """Take deterministic, evenly spaced elements without introducing random-order instability."""
    if count <= 0:
        return []
    if len(items) < count:
        raise ValueError(f"Need {count} candidates, found {len(items)}")
    if len(items) == count:
        return list(items)
    positions = np.linspace(0, len(items) - 1, count, dtype=np.int64)
    return [items[int(index)] for index in positions]


def haversine_distance_matrix(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    lat = np.radians(np.asarray(latitudes, dtype=np.float64))
    lon = np.radians(np.asarray(longitudes, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def spatial_knn_adjacency(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    k: int,
    huc_codes: list[str] | None = None,
) -> sparse.csr_matrix:
    distances = haversine_distance_matrix(latitudes, longitudes)
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    n = distances.shape[0]
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(n):
        neighbours = np.argsort(distances[i])[1 : min(k + 1, n)]
        for j in neighbours:
            weight = math_exp_safe(-float(distances[i, j]) / max(scale, 1e-6))
            if huc_codes is not None and str(huc_codes[i])[:8] == str(huc_codes[j])[:8]:
                weight *= 1.25
            rows.append(i)
            cols.append(int(j))
            data.append(weight)
    directed = sparse.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    # Maximum symmetrization avoids doubling weights when i and j are mutual kNNs.
    matrix = directed.maximum(directed.T).tocsr()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    return matrix


def math_exp_safe(value: float) -> float:
    return float(np.exp(np.clip(value, -80.0, 80.0)))

