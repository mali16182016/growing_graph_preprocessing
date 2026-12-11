from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from utils import (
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


def tariff_adjacency(tariffs: list[str]) -> sparse.csr_matrix:
    labels = np.asarray(tariffs, dtype=str)
    matrix = (labels[:, None] == labels[None, :]).astype(np.float32)
    np.fill_diagonal(matrix, 0.0)
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return sparse.csr_matrix(matrix / row_sum)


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
    prior = tariff_adjacency(selected["tariff_group"].astype(str).tolist())
    extra = selected[["tariff_group", "first_valid", "last_valid", "valid_halfhours"]].copy()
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
        prior_adj=prior,
        prior_type="tariff_group_similarity",
        node_extra=extra,
        summary_extra={
            "source_households": int(len(stats)),
            "initial_stratified_sample": int(cfg["target_nodes"]),
            "selected_households": int(len(node_ids)),
            "aggregation": "sum of two half-hour kWh readings; an hour is valid only when both readings exist",
            "selection_rule": "arrival-tertile stratification plus end coverage and training-only non-constant check",
            "available_attributes": ["stdorToU", "Tariffs.xlsx schedule"],
            "missing_attribute_note": "ACORN metadata is not present in the acquired dataset.",
            "has_prior": True,
        },
    )
    print(f"Wrote London processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

