from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing_support.utils import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_PROCESSED_ROOT,
    assign_arrival_groups,
    load_config,
    save_standard_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess the original 370-client UCI electricity dataset.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    common = config["common"]
    cfg = config["uci_electricity"]
    path = args.datasets_root / "uci_electricity" / "raw" / "extracted" / "LD2011_2014.txt"
    print(f"Reading {path}", flush=True)
    frame = pd.read_csv(path, sep=";", decimal=",", index_col=0)
    source_timestamps = pd.to_datetime(frame.index)
    raw = frame.to_numpy(dtype=np.float32, copy=True)
    node_ids_all = [str(column) for column in frame.columns]
    finite = np.isfinite(raw)
    nonzero = finite & (raw != 0.0)
    has_nonzero = nonzero.any(axis=0)
    arrivals = np.full(raw.shape[1], -1, dtype=np.int64)
    arrivals[has_nonzero] = np.argmax(nonzero[:, has_nonzero], axis=0)

    total_steps = raw.shape[0]
    train_end = int(total_steps * float(common["split_ratios"][0]))
    test_start = int(total_steps * sum(map(float, common["split_ratios"][:2])))
    lookback = int(cfg["lookback"])
    horizon = int(cfg["horizon"])
    aggregation_factor = 4
    source_lookback = lookback * aggregation_factor
    source_horizon = horizon * aggregation_factor
    eligible = has_nonzero & (arrivals <= train_end - source_lookback)
    eligible &= arrivals + source_lookback + source_horizon < test_start

    # Constant filtering is based strictly on the training interval after arrival.
    train_std = np.zeros(raw.shape[1], dtype=np.float64)
    for node in np.flatnonzero(eligible):
        node_valid = finite[arrivals[node] : train_end, node]
        node_train = raw[arrivals[node] : train_end, node][node_valid]
        train_std[node] = float(np.std(node_train)) if node_train.size else 0.0
    eligible &= train_std > 1e-8
    eligible_indices = np.flatnonzero(eligible)
    if eligible_indices.size < 50:
        raise RuntimeError(f"Only {eligible_indices.size} UCI clients satisfy leakage-safe eligibility")

    # Optimize two tie-safe cut points by node counts, then take the same number
    # from each real arrival stratum. This avoids the former 220/11/9 sample.
    eligible_arrivals = arrivals[eligible_indices]
    source_groups = assign_arrival_groups(eligible_arrivals)
    cohort_members = [
        eligible_indices[source_groups == label] for label in ("early", "mid", "late")
    ]
    per_group = min(int(cfg["target_nodes"]) // 3, *(members.size for members in cohort_members))
    if per_group < 15:
        raise RuntimeError(
            f"UCI real arrival strata are too small for stable evaluation: "
            f"{[members.size for members in cohort_members]}"
        )
    selected_parts: list[np.ndarray] = []
    for members in cohort_members:
        ordered = members[np.lexsort((members, arrivals[members]))]
        positions = np.linspace(0, ordered.size - 1, per_group, dtype=np.int64)
        selected_parts.append(ordered[positions])
    selected = np.sort(np.concatenate(selected_parts))
    target_nodes = int(selected.size)

    raw = raw[:, selected]
    finite = finite[:, selected]
    selected_arrivals = arrivals[selected]
    time_index = np.arange(total_steps)[:, None]
    source_mask = finite & (time_index >= selected_arrivals[None, :])
    if total_steps % aggregation_factor:
        raise RuntimeError("UCI 15-minute time axis is not divisible into complete hours")
    hourly_steps = total_steps // aggregation_factor
    value_blocks = raw.reshape(hourly_steps, aggregation_factor, selected.size)
    mask_blocks = source_mask.reshape(hourly_steps, aggregation_factor, selected.size)
    valid_counts = mask_blocks.sum(axis=1)
    mask = valid_counts == aggregation_factor
    hourly_sum = np.where(mask_blocks, value_blocks, 0.0).sum(axis=1, dtype=np.float64)
    values = np.divide(
        hourly_sum,
        valid_counts,
        out=np.zeros_like(hourly_sum, dtype=np.float64),
        where=valid_counts > 0,
    ).astype(np.float32)
    values[~mask] = 0.0
    timestamps = source_timestamps[::aggregation_factor].to_numpy(dtype="datetime64[s]").astype(str)
    node_ids = [node_ids_all[index] for index in selected]
    eligible_group_by_node = {
        int(node): str(group) for node, group in zip(eligible_indices, source_groups)
    }
    extra = pd.DataFrame(
        {
            "source_column": node_ids,
            "source_arrival_group": [eligible_group_by_node[int(node)] for node in selected],
            "arrival_rule": "first_nonzero_observation",
            "train_std": train_std[selected],
        }
    )
    summary = save_standard_dataset(
        dataset_name="uci_electricity",
        output_dir=args.output_root / "uci_electricity",
        values=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=node_ids,
        frequency="1h",
        lookback=lookback,
        horizon=horizon,
        split_ratios=common["split_ratios"],
        minimum_test_coverage=1.0,
        minimum_pretest_valid=lookback,
        minimum_train_valid=lookback,
        prior_adj=None,
        prior_type=None,
        node_extra=extra,
        summary_extra={
            "source_file": str(path),
            "source_clients": int(frame.shape[1]),
            "eligible_clients_before_sampling": int(eligible_indices.size),
            "eligible_arrival_stratum_sizes": {
                label: int(members.size)
                for label, members in zip(("early", "mid", "late"), cohort_members)
            },
            "sampled_clients_per_arrival_stratum": int(per_group),
            "target_nodes": int(target_nodes),
            "selected_clients": int(selected.size),
            "selection_rule": (
                "non-all-zero, non-constant on training observations, arrival early enough for training "
                "and unified test lookback; optimize tie-safe arrival cut points by node counts and "
                "deterministically sample the same number from each real arrival stratum"
            ),
            "arrival_rule": "first nonzero observation; subsequent finite zeros remain valid observations",
            "aggregation": (
                "hourly mean of four 15-minute power readings; an hour is valid only when all four "
                "post-arrival readings are finite"
            ),
            "has_prior": False,
        },
    )
    print(f"Wrote UCI processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

