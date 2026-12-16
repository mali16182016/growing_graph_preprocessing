from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from preprocessing_support.utils import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_PROCESSED_ROOT,
    deterministic_take,
    load_config,
    save_standard_dataset,
)


def numeric_suffix(path: Path) -> int:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else 10**9


def scan_households(files: list[Path]) -> pd.DataFrame:
    first: dict[str, str] = {}
    last: dict[str, str] = {}
    valid_counts: Counter[str] = Counter()
    tariff_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for file_index, path in enumerate(files, start=1):
        for frame in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=250_000):
            frame.columns = [str(column).strip() for column in frame.columns]
            value_col = next(column for column in frame.columns if column.startswith("KWH/hh"))
            ids = frame["LCLid"].astype(str).str.strip()
            times = frame["DateTime"].astype(str).str.strip()
            values = pd.to_numeric(
                frame[value_col].astype(str).str.strip().str.replace(",", ".", regex=False),
                errors="coerce",
            )
            valid = ids.ne("") & times.ne("") & values.notna()
            if valid.any():
                valid_frame = pd.DataFrame({"node_id": ids[valid], "time": times[valid]})
                local_first = valid_frame.groupby("node_id")["time"].min()
                local_last = valid_frame.groupby("node_id")["time"].max()
                for node, value in local_first.items():
                    first[node] = min(first.get(node, value), value)
                for node, value in local_last.items():
                    last[node] = max(last.get(node, value), value)
                for node, count in ids[valid].value_counts().items():
                    valid_counts[node] += int(count)
                tariff_frame = pd.DataFrame(
                    {"node_id": ids[valid], "tariff": frame.loc[valid, "stdorToU"].astype(str).str.strip()}
                )
                for (node, tariff), count in tariff_frame.value_counts().items():
                    tariff_counts[node][tariff] += int(count)
        if file_index == 1 or file_index % 10 == 0 or file_index == len(files):
            print(f"London pass 1: {file_index}/{len(files)} files, households={len(first)}", flush=True)
    rows = []
    for node in sorted(first):
        rows.append(
            {
                "node_id": node,
                "first_valid": first[node],
                "last_valid": last[node],
                "valid_halfhours": valid_counts[node],
                "tariff_group": tariff_counts[node].most_common(1)[0][0],
            }
        )
    result = pd.DataFrame(rows)
    result["first_valid"] = pd.to_datetime(result["first_valid"])
    result["last_valid"] = pd.to_datetime(result["last_valid"])
    return result


def select_stratified(
    stats: pd.DataFrame,
    target_nodes: int,
    lookback: int,
    horizon: int,
    split_ratios: list[float],
) -> pd.DataFrame:
    grid_start = stats["first_valid"].min().floor("h")
    grid_end = stats["last_valid"].max().floor("h")
    total_steps = int((grid_end - grid_start) / pd.Timedelta(hours=1)) + 1
    train_end = int(total_steps * float(split_ratios[0]))
    test_start = int(total_steps * sum(map(float, split_ratios[:2])))
    arrival = ((stats["first_valid"].dt.floor("h") - grid_start) / pd.Timedelta(hours=1)).astype(int)
    last = ((stats["last_valid"].dt.floor("h") - grid_start) / pd.Timedelta(hours=1)).astype(int)
    eligible = stats[(arrival <= train_end - lookback) & (arrival + lookback + horizon < test_start)]
    eligible = eligible[last.loc[eligible.index] >= total_steps - 48].copy()
    eligible = eligible.sort_values(["first_valid", "node_id"]).reset_index(drop=True)
    if len(eligible) < target_nodes:
        raise RuntimeError(f"Only {len(eligible)} London households satisfy arrival/end eligibility")
    strata = np.array_split(np.arange(len(eligible)), 3)
    per_group = [target_nodes // 3] * 3
    for index in range(target_nodes % 3):
        per_group[index] += 1
    selected_indices: list[int] = []
    for positions, count in zip(strata, per_group):
        chosen = deterministic_take(list(map(int, positions)), count)
        selected_indices.extend(chosen)
    return eligible.iloc[selected_indices].sort_values(["first_valid", "node_id"]).reset_index(drop=True)


def aggregate_selected(
    files: list[Path], selected: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid_start = selected.attrs["grid_start"]
    grid_end = selected.attrs["grid_end"]
    timestamps_dt = pd.date_range(grid_start, grid_end, freq="1h")
    node_ids = selected["node_id"].tolist()
    node_to_index = {node: index for index, node in enumerate(node_ids)}
    sums = np.zeros((len(timestamps_dt), len(node_ids)), dtype=np.float32)
    counts = np.zeros((len(timestamps_dt), len(node_ids)), dtype=np.uint8)
    selected_set = set(node_ids)
    for file_index, path in enumerate(files, start=1):
        for frame in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=250_000):
            frame.columns = [str(column).strip() for column in frame.columns]
            ids = frame["LCLid"].astype(str).str.strip()
            keep = ids.isin(selected_set)
            if not keep.any():
                continue
            part = frame.loc[keep].copy()
            part_ids = part["LCLid"].astype(str).str.strip()
            value_col = next(column for column in part.columns if column.startswith("KWH/hh"))
            values = pd.to_numeric(
                part[value_col].astype(str).str.strip().str.replace(",", ".", regex=False),
                errors="coerce",
            )
            times = pd.to_datetime(part["DateTime"], errors="coerce").dt.floor("h")
            valid = values.notna() & times.notna()
            if not valid.any():
                continue
            row_indices = ((times[valid] - grid_start) / pd.Timedelta(hours=1)).astype(np.int64).to_numpy()
            col_indices = part_ids[valid].map(node_to_index).to_numpy(dtype=np.int64)
            vals = values[valid].to_numpy(dtype=np.float32)
            in_range = (row_indices >= 0) & (row_indices < len(timestamps_dt))
            np.add.at(sums, (row_indices[in_range], col_indices[in_range]), vals[in_range])
            np.add.at(counts, (row_indices[in_range], col_indices[in_range]), 1)
        if file_index == 1 or file_index % 10 == 0 or file_index == len(files):
            print(f"London pass 2: {file_index}/{len(files)} files", flush=True)
    mask = counts >= 2
    values = np.where(mask, sums, 0.0).astype(np.float32)
    timestamps = timestamps_dt.to_numpy(dtype="datetime64[s]").astype(str)
    return values, mask.astype(np.uint8), timestamps


def training_attribute_features(
    values: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    train_end: int,
    tariffs: list[str],
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Build static node attributes using training observations only."""
    dates = pd.to_datetime(timestamps[:train_end])
    hours = dates.hour.to_numpy()
    weekends = np.asarray(dates.dayofweek >= 5, dtype=bool)
    peak_hours = (hours >= 17) & (hours <= 21)
    tariff_values = sorted(set(map(str, tariffs)))
    tariff_code = {label: index for index, label in enumerate(tariff_values)}
    rows: list[list[float]] = []
    for node, tariff in enumerate(tariffs):
        valid = mask[:train_end, node].astype(bool)
        observed = values[:train_end, node]
        mean = float(observed[valid].mean())
        std = float(observed[valid].std())
        peak = float(observed[valid & peak_hours].mean())
        offpeak = float(observed[valid & ~peak_hours].mean())
        weekend = float(observed[valid & weekends].mean())
        weekday = float(observed[valid & ~weekends].mean())
        rows.append(
            [
                np.log1p(max(mean, 0.0)),
                std / max(abs(mean), 1e-6),
                peak / max(abs(offpeak), 1e-6),
                weekend / max(abs(weekday), 1e-6),
                float(tariff_code[str(tariff)]),
            ]
        )
    names = ["log_mean_load", "coefficient_of_variation", "peak_offpeak_ratio", "weekend_weekday_ratio", "tariff_code"]
    raw_features = np.asarray(rows, dtype=np.float64)
    feature_mean = raw_features.mean(axis=0)
    feature_std = raw_features.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    standardized = ((raw_features - feature_mean) / feature_std).astype(np.float32)
    raw_frame = pd.DataFrame(raw_features, columns=[f"train_{name}" for name in names])
    return standardized, raw_frame, names


def degree_capped_attribute_graph(features: np.ndarray, k: int) -> sparse.csr_matrix:
    """Greedy symmetric attribute graph with degree never exceeding k."""
    node_count = features.shape[0]
    if not 1 <= k < node_count:
        raise ValueError(f"prior_k must be in [1, N-1], got {k}")
    differences = features[:, None, :] - features[None, :, :]
    distances = np.sqrt(np.square(differences, dtype=np.float64).sum(axis=2))
    upper_i, upper_j = np.triu_indices(node_count, k=1)
    pair_distances = distances[upper_i, upper_j]
    order = np.argsort(pair_distances, kind="stable")
    positive = pair_distances[pair_distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    degrees = np.zeros(node_count, dtype=np.int64)
    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []
    for position in order:
        left = int(upper_i[position])
        right = int(upper_j[position])
        if degrees[left] >= k or degrees[right] >= k:
            continue
        weight = float(np.exp(-pair_distances[position] / max(scale, 1e-8)))
        rows.extend([left, right])
        cols.extend([right, left])
        weights.extend([weight, weight])
        degrees[left] += 1
        degrees[right] += 1
        if np.all(degrees >= k):
            break
    if np.any(degrees == 0):
        raise RuntimeError("Attribute graph construction produced an isolated London node")
    return sparse.csr_matrix((weights, (rows, cols)), shape=(node_count, node_count), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess London Smart Meter data.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    common = config["common"]
    cfg = config["london_smart_meters"]
    csv_dir = args.datasets_root / "london_smart_meters" / "raw" / "partitioned_csv" / "Small LCL Data"
    files = sorted(csv_dir.glob("*.csv"), key=numeric_suffix)
    if len(files) != 168:
        raise RuntimeError(f"Expected 168 London CSV files, found {len(files)}")
    stats = scan_households(files)
    selected = select_stratified(
        stats,
        int(cfg["target_nodes"]),
        int(cfg["lookback"]),
        int(cfg["horizon"]),
        common["split_ratios"],
    )
    selected.attrs["grid_start"] = stats["first_valid"].min().floor("h")
    selected.attrs["grid_end"] = stats["last_valid"].max().floor("h")
    values, mask, timestamps = aggregate_selected(files, selected)

    train_end = int(values.shape[0] * float(common["split_ratios"][0]))
    test_start = int(values.shape[0] * sum(map(float, common["split_ratios"][:2])))
    test_coverage = mask[test_start:].mean(axis=0)
    pretest_valid = mask[:test_start].sum(axis=0)
    train_std = np.zeros(values.shape[1], dtype=np.float64)
    for node in range(values.shape[1]):
        train_values = values[:train_end, node][mask[:train_end, node].astype(bool)]
        train_std[node] = float(np.std(train_values)) if train_values.size else 0.0
    keep = (test_coverage >= float(cfg["minimum_test_coverage"]))
    keep &= pretest_valid >= int(cfg["lookback"])
    keep &= train_std > 1e-8
    if keep.sum() < 150:
        raise RuntimeError(f"Only {int(keep.sum())} London nodes pass final coverage/variance checks")
    selected = selected.loc[keep].reset_index(drop=True)
    values = values[:, keep]
    mask = mask[:, keep]
    node_ids = selected["node_id"].tolist()
    tariffs = selected["tariff_group"].astype(str).tolist()
    static_features, raw_feature_frame, feature_names = training_attribute_features(
        values, mask, timestamps, train_end, tariffs
    )
    prior = degree_capped_attribute_graph(static_features, int(cfg["prior_k"]))
    degrees = np.diff(prior.indptr)
    extra = selected[["tariff_group", "first_valid", "last_valid", "valid_halfhours"]].copy()
    extra = pd.concat([extra.reset_index(drop=True), raw_feature_frame], axis=1)
    extra["source_first_valid"] = extra.pop("first_valid").astype(str)
    extra["source_last_valid"] = extra.pop("last_valid").astype(str)
    extra["arrival_rule"] = "first_complete_hour_with_two_valid_halfhour_readings"

    summary = save_standard_dataset(
        dataset_name="london_smart_meters",
        output_dir=args.output_root / "london_smart_meters",
        values=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=node_ids,
        frequency="1h",
        lookback=int(cfg["lookback"]),
        horizon=int(cfg["horizon"]),
        split_ratios=common["split_ratios"],
        minimum_test_coverage=float(cfg["minimum_test_coverage"]),
        minimum_pretest_valid=int(cfg["lookback"]),
        minimum_train_valid=int(cfg["lookback"]),
        prior_adj=prior,
        prior_type="train_only_attribute_similarity_degree_capped",
        node_extra=extra,
        summary_extra={
            "source_households": int(len(stats)),
            "initial_stratified_sample": int(cfg["target_nodes"]),
            "selected_households": int(len(node_ids)),
            "aggregation": "sum of two half-hour kWh readings; an hour is valid only when both readings exist",
            "selection_rule": "arrival-tertile stratification plus end coverage and training-only non-constant check",
            "available_attributes": ["stdorToU", "Tariffs.xlsx schedule"],
            "static_features_file": "node_static_features.npy",
            "static_feature_names": feature_names,
            "static_feature_fit_scope": "training split valid observations only",
            "prior_k": int(cfg["prior_k"]),
            "prior_degree_min": int(degrees.min()),
            "prior_degree_median": float(np.median(degrees)),
            "prior_degree_max": int(degrees.max()),
            "missing_attribute_note": "ACORN metadata is not present in the acquired dataset.",
            "has_prior": True,
        },
    )
    output_dir = args.output_root / "london_smart_meters"
    np.save(output_dir / "node_static_features.npy", static_features, allow_pickle=False)
    (output_dir / "node_static_feature_names.json").write_text(
        json.dumps(feature_names, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote London processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

