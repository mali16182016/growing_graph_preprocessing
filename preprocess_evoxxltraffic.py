from __future__ import annotations

import argparse
import gc
import gzip
import json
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

    samples_per_output = 60 // int(entries[0]["interval_minutes"])
    if any(60 % int(entry["interval_minutes"]) for entry in entries):
        raise RuntimeError("Configured hourly aggregation requires an interval that divides 60 minutes")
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
    if len(np.unique(timestamps)) != len(timestamps) or np.any(timestamps[1:] <= timestamps[:-1]):
        raise RuntimeError("Evo timestamp blocks are not a unique increasing regular grid")

    final_entry = entries[-1]
    final_order = list(map(int, final_entry["sensor_ids"]))
    final_index = {sensor: index for index, sensor in enumerate(final_order)}
    with np.load(root / Path(final_entry["graph"]), allow_pickle=False) as graph_archive:
        graph = np.asarray(graph_archive["x"], dtype=np.float32)
    indices = [final_index[sensor] for sensor in selected_ids]
    prior = sparse.csr_matrix(graph[np.ix_(indices, indices)], dtype=np.float32)
    prior.setdiag(0.0)
    prior.eliminate_zeros()

    coordinates_path = root / "coordinates" / f"coordinates_{cfg['district']}.csv.gz"
    with gzip.open(coordinates_path, "rt", encoding="utf-8") as handle:
        coordinates = pd.read_csv(handle)
    coordinates = coordinates[
        (coordinates["year"] == end_year) & coordinates["sensor_id"].isin(selected_ids)
    ].drop_duplicates("sensor_id").set_index("sensor_id")
    extra = pd.DataFrame(
        {
            "district": cfg["district"],
            "source_first_seen_year": [first_seen[sensor] for sensor in selected_ids],
            "latitude": [coordinates.loc[sensor, "lat"] if sensor in coordinates.index else np.nan for sensor in selected_ids],
            "longitude": [coordinates.loc[sensor, "lon"] if sensor in coordinates.index else np.nan for sensor in selected_ids],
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
        lookback=int(cfg["lookback"]),
        horizon=int(cfg["horizon"]),
        split_ratios=common["split_ratios"],
        minimum_test_coverage=float(cfg["minimum_test_coverage"]),
        minimum_pretest_valid=int(cfg["lookback"]),
        minimum_train_valid=int(cfg["lookback"]),
        prior_adj=prior,
        prior_type="EvoXXLTraffic_final_year_road_spatial_adjacency",
        node_extra=extra,
        summary_extra={
            "district": cfg["district"],
            "years": expected_years,
            "source_matrix_note": (
                "Official full_year/x matrices are already filled, then aggregated from 5-minute to hourly means. "
                "An output hour is valid only when all 12 stored slots are finite. Original reporting gaps cannot "
                "be reconstructed from the filled source matrices."
            ),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

