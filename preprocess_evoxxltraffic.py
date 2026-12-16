from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from preprocessing_support.inspect_evoxxltraffic_caches import inspect_caches
from preprocessing_support.utils import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_PROCESSED_ROOT,
    chronological_splits,
    deterministic_take,
    first_valid_indices,
    haversine_distance_matrix,
    load_config,
    save_standard_dataset,
)


def inspect_boundary(
    values: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    node_ids: list[int],
    boundary: int,
    lookback: int,
) -> dict:
    """Report exact constant runs crossing a boundary in the stored hourly data."""
    left, right = boundary - 1, boundary
    equal = (mask[left] == 1) & (mask[right] == 1) & (values[left] == values[right])
    runs = []
    for column in np.flatnonzero(equal):
        level = values[right, column]
        lo, hi = left, right
        while lo > 0 and mask[lo - 1, column] and values[lo - 1, column] == level:
            lo -= 1
        while hi + 1 < len(values) and mask[hi + 1, column] and values[hi + 1, column] == level:
            hi += 1
        runs.append({
            "node_id": str(node_ids[column]),
            "value": float(level),
            "left_hours": int(boundary - lo),
            "right_hours": int(hi + 1 - boundary),
            "span_hours": int(hi + 1 - lo),
            "start": str(timestamps[lo]),
            "end_inclusive": str(timestamps[hi]),
        })
    return {
        "index": boundary,
        "left_timestamp": str(timestamps[left]),
        "right_timestamp": str(timestamps[right]),
        "crossing_constant_runs": len(runs),
        "zero_crossing_runs": sum(run["value"] == 0 for run in runs),
        "nonzero_crossing_runs": sum(run["value"] != 0 for run in runs),
        "maximum_run_hours": max((run["span_hours"] for run in runs), default=0),
        "runs_spanning_at_least_one_lookback": sorted(
            [run for run in runs if run["span_hours"] >= lookback],
            key=lambda run: (-run["span_hours"], run["node_id"]),
        ),
    }


def dated_prior(
    root: Path, district: str, source_entry: dict, selected_ids: list[int],
) -> tuple[sparse.csr_matrix, pd.DataFrame, dict]:
    """Build proximity from metadata dated no later than the training-year catalog anchor."""
    source_year = int(source_entry["year"])
    anchor = pd.Timestamp(source_entry["start"]).normalize()
    coordinates_path = root / "coordinates" / f"coordinates_{district}.csv.gz"
    with gzip.open(coordinates_path, "rt", encoding="utf-8") as handle:
        coordinate_history = pd.read_csv(handle)
    coordinates = coordinate_history.loc[coordinate_history["year"] == source_year].set_index("sensor_id")
    if not coordinates.index.is_unique or set(coordinates.index) != set(map(int, source_entry["sensor_ids"])):
        raise ValueError("Dated coordinates do not match the training-year sensor catalog")
    snapshot = pd.to_datetime(coordinates["dated_snapshot"], errors="coerce")
    available = (
        snapshot.notna() & (snapshot <= anchor)
        & coordinates["dated_lat"].between(-90, 90) & coordinates["dated_lon"].between(-180, 180)
    )
    reference = coordinates.loc[available]
    distances = haversine_distance_matrix(
        reference["dated_lat"].to_numpy(), reference["dated_lon"].to_numpy(),
    )
    sigma = float(distances[distances > 0].std())
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Dated coordinate reference has no usable distance scale")
    historical = coordinate_history.loc[coordinate_history["year"] <= source_year].copy()
    historical["dated_snapshot"] = pd.to_datetime(historical["dated_snapshot"], errors="coerce")
    historical = historical.loc[
        historical["dated_snapshot"].notna() & (historical["dated_snapshot"] <= anchor)
        & historical["dated_lat"].between(-90, 90) & historical["dated_lon"].between(-180, 180)
    ]
    by_sensor = historical.sort_values("year").drop_duplicates("sensor_id", keep="last").set_index("sensor_id")
    missing = sorted(set(selected_ids) - set(by_sensor.index))
    if missing:
        raise ValueError(f"Selected sensors lack coordinates dated on or before {anchor.date()}: {missing}")
    selected = by_sensor.loc[selected_ids]
    distances = haversine_distance_matrix(selected["dated_lat"].to_numpy(), selected["dated_lon"].to_numpy())
    weights = np.exp(-np.square(distances / sigma))
    weights[weights < 0.1] = 0.0
    np.fill_diagonal(weights, 0.0)
    info = {
        "coordinates_file": str(coordinates_path),
        "catalog_year": source_year,
        "snapshot_deadline": str(anchor.date()),
        "latest_selected_snapshot": str(selected["dated_snapshot"].max().date()),
        "selected_nodes_using_earlier_catalog_coordinates": int((selected["year"] < source_year).sum()),
        "kernel_distance_sigma_km": sigma,
        "kernel_reference_nodes": int(len(reference)),
    }
    return sparse.csr_matrix(weights, dtype=np.float32), selected, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess a growing PeMS subgraph from EvoXXLTraffic.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    common = config["common"]
    cfg = config["evoxxltraffic"]
    root = args.datasets_root / "evoxxltraffic"
    catalog = json.loads((root / "full_year" / "catalog.json").read_text(encoding="utf-8"))["entries"]
    entries = sorted(
        [
            entry
            for entry in catalog
            if entry["district"] == cfg["district"]
            and int(cfg["start_year"]) <= int(entry["year"]) <= int(cfg["end_year"])
        ],
        key=lambda item: item["year"],
    )
    expected_years = list(range(int(cfg["start_year"]), int(cfg["end_year"]) + 1))
    if [int(entry["year"]) for entry in entries] != expected_years:
        raise RuntimeError("Configured Evo window is not a complete sequence of catalog years")
    cache_audit = inspect_caches(root, cfg["district"], expected_years)
    if cache_audit["continuous_multi_year_coverage"]:
        raise RuntimeError("This entry point is for the audited prefilled branch; continuous masked caches are now available")

    final_ids = set(map(int, entries[-1]["sensor_ids"]))
    first_seen: dict[int, int] = {}
    for entry in entries:
        for sensor in map(int, entry["sensor_ids"]):
            if sensor in final_ids:
                first_seen.setdefault(sensor, int(entry["year"]))
    start_year = int(cfg["start_year"])
    end_year = int(cfg["end_year"])
    early = sorted(sensor for sensor, year in first_seen.items() if year == start_year)
    mid = sorted(sensor for sensor, year in first_seen.items() if start_year < year < end_year - 1)
    # Nodes first seen in the final year would have no training observations under
    # a 70/10/20 split. The late cohort therefore uses the penultimate year only.
    late = sorted(sensor for sensor, year in first_seen.items() if year == end_year - 1)
    target = int(cfg["target_nodes"])
    group_counts = [target // 3] * 3
    for index in range(target % 3):
        group_counts[index] += 1
    selected_ids = (
        deterministic_take(early, group_counts[0])
        + deterministic_take(mid, group_counts[1])
        + deterministic_take(late, group_counts[2])
    )
    selected_ids = sorted(selected_ids, key=lambda sensor: (first_seen[sensor], sensor))
    selected_index = {sensor: index for index, sensor in enumerate(selected_ids)}

    intervals = {int(entry["interval_minutes"]) for entry in entries}
    interval = int(entries[0]["interval_minutes"])
    if len(intervals) != 1 or interval <= 0 or 60 % interval:
        raise RuntimeError("Configured hourly aggregation requires an interval that divides 60 minutes")
    samples_per_output = 60 // interval
    if any(int(entry["slots"]) % samples_per_output for entry in entries):
        raise RuntimeError("Evo annual slots are not divisible by the hourly aggregation factor")
    total_steps = sum(int(entry["slots"]) // samples_per_output for entry in entries)
    values = np.zeros((total_steps, len(selected_ids)), dtype=np.float32)
    mask = np.zeros((total_steps, len(selected_ids)), dtype=np.uint8)
    timestamps_parts: list[np.ndarray] = []
    offset = 0
    for entry in entries:
        path = root / Path(entry["file"])
        print(f"Reading Evo {entry['district']} {entry['year']}: {path.name}", flush=True)
        with np.load(path, allow_pickle=False) as archive:
            source = archive["x"]
            source_ids = list(map(int, entry["sensor_ids"]))
            source_index = {sensor: index for index, sensor in enumerate(source_ids)}
            present = [sensor for sensor in selected_ids if sensor in source_index]
            source_columns = [source_index[sensor] for sensor in present]
            target_columns = [selected_index[sensor] for sensor in present]
            block_5min = np.asarray(source[:, source_columns], dtype=np.float32)
            hourly_shape = (block_5min.shape[0] // samples_per_output, samples_per_output, len(present))
            reshaped = block_5min.reshape(hourly_shape)
            finite = np.isfinite(reshaped)
            counts = finite.sum(axis=1)
            sums = np.where(finite, reshaped, 0.0).sum(axis=1, dtype=np.float64)
            hourly_mask = counts == samples_per_output
            block = np.divide(
                sums,
                counts,
                out=np.zeros_like(sums, dtype=np.float64),
                where=counts > 0,
            ).astype(np.float32)
            values[offset : offset + block.shape[0], target_columns] = np.where(hourly_mask, block, 0.0)
            mask[offset : offset + block.shape[0], target_columns] = hourly_mask.astype(np.uint8)
            block_rows = block.shape[0]
        timestamp_block = pd.date_range(
            pd.Timestamp(entry["start"]), periods=int(entry["slots"]) // samples_per_output, freq="1h"
        ).to_numpy(dtype="datetime64[s]").astype(str)
        timestamps_parts.append(timestamp_block)
        offset += block_rows
        del source, block_5min, reshaped, block
        gc.collect()
    timestamps = np.concatenate(timestamps_parts)
    if np.any(np.diff(timestamps.astype("datetime64[s]")) != np.timedelta64(1, "h")):
        raise RuntimeError("Evo timestamp blocks are not a unique increasing regular grid")

    lookback, horizon = int(cfg["lookback"]), int(cfg["horizon"])
    splits = chronological_splits(
        total_steps, first_valid_indices(mask), lookback, horizon, common["split_ratios"],
        evaluation_gap_steps=lookback,
    )
    training_boundary = pd.Timestamp(str(timestamps[splits["train_end"]]))
    training_entry = next(
        entry for entry in reversed(entries) if pd.Timestamp(entry["start"]) < training_boundary
    )
    prior, coordinates, prior_audit = dated_prior(root, cfg["district"], training_entry, selected_ids)
    boundary_checks = {
        key: inspect_boundary(values, mask, timestamps, selected_ids, splits[key], lookback)
        for key in ("train_end", "val_start", "val_end", "test_start")
    }
    extra = pd.DataFrame(
        {
            "district": cfg["district"],
            "source_first_seen_year": [first_seen[sensor] for sensor in selected_ids],
            "latitude": coordinates["dated_lat"].to_numpy(),
            "longitude": coordinates["dated_lon"].to_numpy(),
            "coordinate_snapshot_date": coordinates["dated_snapshot"].dt.strftime("%Y-%m-%d").to_numpy(),
            "arrival_rule": "first_catalog_year_in_selected_window",
        }
    )
    summary = save_standard_dataset(
        dataset_name="evoxxltraffic",
        output_dir=args.output_root / "evoxxltraffic",
        values=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=[str(sensor) for sensor in selected_ids],
        frequency="1h",
        lookback=lookback,
        horizon=horizon,
        split_ratios=common["split_ratios"],
        minimum_test_coverage=float(cfg["minimum_test_coverage"]),
        minimum_pretest_valid=int(cfg["lookback"]),
        minimum_train_valid=int(cfg["lookback"]),
        prior_adj=prior,
        prior_type="EvoXXLTraffic_training_catalog_dated_geographic_proximity",
        evaluation_gap_steps=lookback,
        node_extra=extra,
        summary_extra={
            "district": cfg["district"],
            "years": expected_years,
            "source_matrix_note": (
                "Official full_year/x matrices are already filled, then aggregated from 5-minute to hourly means. "
                "An output hour is valid only when all 12 stored slots are finite. Original reporting gaps cannot "
                "be reconstructed from the filled source matrices."
            ),
            "leakage_audit": {
                "source_type": "official_full_year_prefilled",
                "reporting_label": "Official prefilled continuous benchmark",
                "reporting_label_zh": "官方预填充连续基准",
                "backward_fill_caveat": (
                    "The publisher forward-fills, backward-fills, then zero-fills remaining gaps in full_year/x. "
                    "A finite-data mask cannot distinguish observed values, filled values and zero placeholders. "
                    "Split isolation limits input-target overlap across partitions but cannot undo source imputation "
                    "or certify a leakage-free raw-observation benchmark."
                ),
                "raw_observation_mask_available_for_continuous_source": False,
                "cache_probe": cache_audit,
                "boundary_check_resolution": "1h exact-equal observed-by-proxy runs; heuristic only",
                "boundary_checks": boundary_checks,
                "evaluation_isolation": {
                    "guard_steps": lookback,
                    "val_first_history_start": splits["val_start"] - lookback,
                    "test_first_history_start": splits["test_start"] - lookback,
                    "targets_in_guard_intervals_excluded": True,
                },
                "selection_scope": (
                    "Retrospective fixed final-graph panel constrained to final catalog membership and pretrain arrival. "
                    "Keep this panel separate from a causal online node-selection claim."
                ),
                "dated_prior": prior_audit,
            },
            "selection_cohorts": {
                "early_year": start_year,
                "mid_years": list(range(start_year + 1, end_year - 1)),
                "late_years": [end_year - 1],
                "nodes_per_cohort": group_counts,
            },
            "has_prior": True,
        },
    )
    print(f"Wrote Evo processed dataset: T={summary['T']}, N={summary['N']}")
    print(f"Evaluation splits with {lookback}h lookback isolation: {summary['splits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

