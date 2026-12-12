from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from utils import DEFAULT_DATASETS_ROOT, DEFAULT_PROCESSED_ROOT, load_config, save_standard_dataset


NODE_PATTERN = re.compile(r"^E(\d+)S(\d+)$")


def engineering_order(node_ids: list[str]) -> list[str]:
    middle: list[tuple[int, int, str]] = []
    unknown: list[str] = []
    for node in node_ids:
        if node in {"CW1", "CE1"}:
            continue
        match = NODE_PATTERN.fullmatch(node)
        if match:
            middle.append((int(match.group(1)), int(match.group(2)), node))
        else:
            unknown.append(node)
    if unknown:
        raise ValueError(f"Unrecognized HZMB node identifiers: {unknown}")
    ordered = (["CW1"] if "CW1" in node_ids else [])
    ordered += [item[2] for item in sorted(middle)]
    ordered += (["CE1"] if "CE1" in node_ids else [])
    if len(ordered) != len(node_ids) or set(ordered) != set(node_ids):
        raise ValueError("Engineering ordering omitted or duplicated HZMB nodes")
    return ordered


def chain_adjacency(node_count: int) -> sparse.csr_matrix:
    if node_count < 2:
        return sparse.csr_matrix((node_count, node_count), dtype=np.float32)
    source = np.arange(node_count - 1, dtype=np.int64)
    target = source + 1
    rows = np.concatenate([source, target])
    cols = np.concatenate([target, source])
    data = np.ones(rows.size, dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(node_count, node_count))


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess the HZMB growing monitoring graph.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    common = config["common"]
    cfg = config["hzmb"]
    path = args.datasets_root / "hzmb" / "aligned_absolute_wide_deduplicated.csv"
    frame = pd.read_csv(path)
    if "time" not in frame.columns:
        raise ValueError("HZMB source must contain a time column")
    timestamps_dt = pd.to_datetime(frame["time"], errors="raise")
    expected = pd.date_range(timestamps_dt.iloc[0], timestamps_dt.iloc[-1], freq="1D")
    if not timestamps_dt.is_unique or not timestamps_dt.is_monotonic_increasing:
        raise ValueError("HZMB dates must be unique and increasing")
    if not np.array_equal(timestamps_dt.to_numpy(), expected.to_numpy()):
        raise ValueError("HZMB must form a complete daily calendar")

    source_nodes = [str(column) for column in frame.columns if column != "time"]
    node_ids = engineering_order(source_nodes)
    numeric = frame[node_ids].apply(pd.to_numeric, errors="coerce")
    raw = numeric.to_numpy(dtype=np.float32)
    mask = np.isfinite(raw)
    values = np.where(mask, raw, 0.0).astype(np.float32)
    timestamps = timestamps_dt.to_numpy(dtype="datetime64[D]").astype(str)

    metadata_rows: list[dict[str, object]] = []
    for spatial_order, node in enumerate(node_ids):
        match = NODE_PATTERN.fullmatch(node)
        metadata_rows.append(
            {
                "spatial_order": spatial_order,
                "element_id": int(match.group(1)) if match else np.nan,
                "segment_id": int(match.group(2)) if match else 1,
                "arrival_rule": "first_finite_daily_observation",
            }
        )
    extra = pd.DataFrame(metadata_rows)
    prior = chain_adjacency(len(node_ids))
    lookback = int(cfg["lookback"])

    summary = save_standard_dataset(
        dataset_name="hzmb",
        output_dir=args.output_root / "hzmb",
        values=values,
        mask=mask.astype(np.uint8),
        timestamps=timestamps,
        node_ids=node_ids,
        frequency="1D",
        lookback=lookback,
        horizon=int(cfg["horizon"]),
        split_ratios=common["split_ratios"],
        minimum_test_coverage=float(cfg["minimum_test_coverage"]),
        minimum_pretest_valid=lookback,
        minimum_train_valid=lookback,
        prior_adj=prior,
        prior_type="engineering_spatial_chain_from_element_segment_order",
        node_extra=extra,
        summary_extra={
            "source_file": str(path),
            "source_nodes": len(source_nodes),
            "selected_nodes": len(node_ids),
            "spatial_order_rule": "CW1, then E<number>S<number>, then CE1",
            "prior_scope_note": (
                "The available identifiers support an engineering spatial chain. Verified mileage and geology "
                "attributes are not present locally, so geology-similarity edges are deliberately not invented."
            ),
            "has_prior": True,
        },
    )
    print(f"Wrote HZMB processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
