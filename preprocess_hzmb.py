from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from preprocessing_support.hzmb_design_prior import (
    DESIGN_SOURCES,
    JOINT_GAP_M,
    PRIOR_TYPE,
    REGIME_MAX_DEGREE,
    RELATION_FILES,
    SEGMENT_LENGTH_M,
    STATIC_FEATURE_NAMES,
    build_design_prior,
    design_position,
    relation_stats,
)
from preprocessing_support.utils import DEFAULT_DATASETS_ROOT, DEFAULT_PROCESSED_ROOT, load_config, save_standard_dataset


def engineering_order(node_ids: list[str]) -> list[str]:
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("Duplicate HZMB node identifiers")
    return sorted(node_ids, key=design_position)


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
    design = build_design_prior(node_ids)
    numeric = frame[node_ids].apply(pd.to_numeric, errors="coerce")
    raw = numeric.to_numpy(dtype=np.float32)
    mask = np.isfinite(raw)
    values = np.where(mask, raw, 0.0).astype(np.float32)
    timestamps = timestamps_dt.to_numpy(dtype="datetime64[D]").astype(str)

    metadata_rows: list[dict[str, object]] = []
    for spatial_order, node in enumerate(node_ids):
        element, segment = design_position(node)
        metadata_rows.append(
            {
                "spatial_order": spatial_order,
                "element_id": element if 1 <= element <= 33 else np.nan,
                "segment_id": segment,
                "arrival_rule": "first_finite_daily_observation",
                **design.node_attributes[spatial_order],
            }
        )
    extra = pd.DataFrame(metadata_rows)
    lookback = int(cfg["lookback"])
    output_dir = args.output_root / "hzmb"
    relation_info = {
        name: {"file": RELATION_FILES[name], **relation_stats(matrix)}
        for name, matrix in design.relations.items()
    }

    summary = save_standard_dataset(
        dataset_name="hzmb",
        output_dir=output_dir,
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
        prior_adj=design.merged,
        prior_type=PRIOR_TYPE,
        node_extra=extra,
        summary_extra={
            "source_file": str(path),
            "source_nodes": len(source_nodes),
            "selected_nodes": len(node_ids),
            "spatial_order_rule": "CW1, then E<number>S<number>, then CE1",
            "prior_relations": relation_info,
            "node_static_features": {
                "file": "node_static_features.npy",
                "names_file": "node_static_feature_names.json",
                "shape": list(design.static_features.shape),
            },
            "design_prior_parameters": {
                "segment_length_m": SEGMENT_LENGTH_M,
                "joint_gap_m": JOINT_GAP_M,
                "intra_weight": "min(0.8, 0.5 * 7 / delta_segments)",
                "regime_max_degree": REGIME_MAX_DEGREE,
                "regime_distance_scale_m": design.regime_distance_scale_m,
                "regime_weight": "0.3 * exp(-distance_m / regime_distance_scale_m)",
                "combination": "elementwise_maximum",
            },
            "design_sources": DESIGN_SOURCES,
            "prior_scope_note": (
                "Node identifiers and engineering design rules are the sole inputs to the three physical "
                "relations and static features. Relative chainage is a modeled monitor-spacing proxy. "
                "Every inter-element transition uses 1 m, including the transitions involving the single "
                "E26 monitor. The union uses elementwise maximum."
            ),
            "has_prior": True,
        },
    )
    for name, matrix in design.relations.items():
        sparse.save_npz(output_dir / RELATION_FILES[name], matrix)
    np.save(output_dir / "node_static_features.npy", design.static_features, allow_pickle=False)
    (output_dir / "node_static_feature_names.json").write_text(
        json.dumps(STATIC_FEATURE_NAMES, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Wrote HZMB processed dataset: T={summary['T']}, N={summary['N']}")
    for name, info in relation_info.items():
        degree = info["degree"]
        print(f"  {name}: {info['undirected_edges']} undirected edges, degree {degree['min']}/{degree['median']:g}/{degree['max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
