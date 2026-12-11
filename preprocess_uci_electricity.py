from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import DEFAULT_DATASETS_ROOT, DEFAULT_PROCESSED_ROOT, load_config, save_standard_dataset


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
    timestamps = pd.to_datetime(frame.index).to_numpy(dtype="datetime64[s]").astype(str)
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
    eligible = has_nonzero & (arrivals <= train_end - lookback)
    eligible &= arrivals + lookback + horizon < test_start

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

    # Keep every scarce mid/late-arrival client, then deterministically subsample the
    # abundant early cohort. Cohorts are based on distinct arrival times so tied
    # clients can never receive contradictory history-group labels.
    target_nodes = min(int(cfg["target_nodes"]), int(eligible_indices.size))
    eligible_arrivals = arrivals[eligible_indices]
    arrival_cohorts = np.array_split(np.unique(eligible_arrivals), 3)
    cohort_members = [
        eligible_indices[np.isin(eligible_arrivals, cohort)] for cohort in arrival_cohorts
    ]
    selected_parts = [cohort_members[1], cohort_members[2]]
    early_quota = target_nodes - sum(part.size for part in selected_parts)
    if early_quota < 1:
        raise RuntimeError("UCI target_nodes is too small to retain all mid/late arrival clients")
    early_order = np.lexsort((cohort_members[0], arrivals[cohort_members[0]]))
    early_candidates = cohort_members[0][early_order]
    if early_candidates.size > early_quota:
        positions = np.linspace(0, early_candidates.size - 1, early_quota, dtype=np.int64)
        early_candidates = early_candidates[positions]
    selected_parts.insert(0, early_candidates)
    selected = np.sort(np.concatenate(selected_parts))

    raw = raw[:, selected]
    finite = finite[:, selected]
    selected_arrivals = arrivals[selected]
    time_index = np.arange(total_steps)[:, None]
    mask = finite & (time_index >= selected_arrivals[None, :])
    values = np.where(mask, raw, 0.0).astype(np.float32)
    node_ids = [node_ids_all[index] for index in selected]
    extra = pd.DataFrame(
        {
            "source_column": node_ids,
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
        frequency="15min",
        lookback=lookback,
        horizon=horizon,
        split_ratios=common["split_ratios"],
        minimum_test_coverage=1.0,
        minimum_pretest_valid=lookback,
        prior_adj=None,
        prior_type=None,
        node_extra=extra,
        summary_extra={
            "source_file": str(path),
            "source_clients": int(frame.shape[1]),
            "eligible_clients_before_sampling": int(eligible_indices.size),
            "target_nodes": int(target_nodes),
            "selected_clients": int(selected.size),
            "selection_rule": (
                "non-all-zero, non-constant on training observations, arrival early enough for training "
                "and unified test lookback; retain all scarce mid/late arrival cohorts and "
                "deterministically subsample the abundant early cohort"
            ),
            "arrival_rule": "first nonzero observation; subsequent finite zeros remain valid observations",
            "has_prior": False,
        },
    )
    print(f"Wrote UCI processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

