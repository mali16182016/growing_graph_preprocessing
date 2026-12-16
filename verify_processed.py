from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from preprocessing_support.extract_usgs_river_graph import BASINS as USGS_BASINS, PRIOR_TYPE as USGS_PRIOR_TYPE
from preprocessing_support.extract_usgs_river_graph import STATION_COLUMNS, load_exports, validate_exports
from preprocessing_support.hzmb_design_prior import (
    PRIOR_TYPE, RELATION_FILES, STATIC_FEATURE_NAMES, build_design_prior, relation_stats,
)
from preprocessing_support.utils import DEFAULT_PROCESSED_ROOT, PROJECT_ROOT, assign_history_groups, spatial_knn_adjacency


EXPECTED_DATASETS = (
    "hzmb",
    "evoxxltraffic",
    "london_smart_meters",
    "uci_electricity",
    "usgs_nhdplus",
)
REQUIRED_META_COLUMNS = {
    "node_id",
    "arrival_idx",
    "arrival_time",
    "valid_length",
    "missing_rate_after_arrival",
    "arrival_group",
    "history_group",
}


def streaming_masked_stats(
    values: np.ndarray,
    mask: np.ndarray,
    stop: int,
    chunk_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node population statistics on train/mask only, without a large copy."""
    node_count = values.shape[1]
    counts = np.zeros(node_count, dtype=np.int64)
    sums = np.zeros(node_count, dtype=np.float64)
    sum_squares = np.zeros(node_count, dtype=np.float64)
    for start in range(0, stop, chunk_rows):
        end = min(start + chunk_rows, stop)
        block_values = np.asarray(values[start:end])
        block_mask = np.asarray(mask[start:end], dtype=bool)
        numeric = block_values.astype(np.float64, copy=False)
        masked = np.where(block_mask, numeric, 0.0)
        counts += block_mask.sum(axis=0, dtype=np.int64)
        sums += masked.sum(axis=0, dtype=np.float64)
        sum_squares += np.square(masked).sum(axis=0, dtype=np.float64)
    if np.any(counts == 0):
        raise AssertionError("one or more nodes have no valid training observations")
    means = sums / counts
    variances = np.maximum(sum_squares / counts - np.square(means), 0.0)
    stds = np.sqrt(variances)
    stds[stds < 1e-8] = 1.0
    return counts, means, stds


def load_summary(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def assert_regular_timestamps(timestamps: np.ndarray) -> int:
    parsed = pd.to_datetime(np.asarray(timestamps, dtype=str), errors="raise")
    nanoseconds = parsed.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    differences = np.diff(nanoseconds)
    if differences.size == 0 or np.any(differences <= 0):
        raise AssertionError("timestamps must be strictly increasing")
    if not np.all(differences == differences[0]):
        raise AssertionError("timestamps must form one regular time grid")
    return int(differences[0] // 1_000_000_000)


def verify_hzmb_design_prior(
    dataset_dir: Path, node_meta: pd.DataFrame, summary: dict[str, Any], prior: sparse.csr_matrix,
) -> dict[str, Any]:
    design = build_design_prior(node_meta["node_id"].tolist())
    if not {"foundation_regime", "alignment", "estimated_chainage_m"} <= set(node_meta.columns):
        raise AssertionError("HZMB design attributes are missing from node_meta.csv")
    for column in ("foundation_regime", "alignment", "estimated_chainage_m"):
        expected = [attributes[column] for attributes in design.node_attributes]
        if not np.array_equal(node_meta[column].to_numpy(), expected):
            raise AssertionError(f"HZMB node_meta.csv {column} disagrees with the design mapping")

    feature_info = summary["node_static_features"]
    features = np.load(dataset_dir / "node_static_features.npy", allow_pickle=False)
    names = json.loads((dataset_dir / "node_static_feature_names.json").read_text(encoding="utf-8"))
    if (
        feature_info["file"] != "node_static_features.npy"
        or feature_info["names_file"] != "node_static_feature_names.json"
        or feature_info["shape"] != list(design.static_features.shape)
        or features.dtype != np.float32
        or names != list(STATIC_FEATURE_NAMES)
        or not np.array_equal(features, design.static_features)
    ):
        raise AssertionError("HZMB static feature files disagree with the design contract")

    relations = summary["prior_relations"]
    if set(relations) != set(RELATION_FILES):
        raise AssertionError("HZMB must declare exactly three design relations")
    merged = sparse.csr_matrix(prior.shape, dtype=np.float32)
    checked = {}
    for name, filename in RELATION_FILES.items():
        matrix = sparse.load_npz(dataset_dir / filename).tocsr()
        if (
            matrix.shape != prior.shape
            or matrix.dtype != np.float32
            or not np.isfinite(matrix.data).all()
            or np.any(matrix.data <= 0)
            or np.any(matrix.diagonal() != 0)
            or (matrix != matrix.T).nnz
        ):
            raise AssertionError(f"Invalid HZMB relation matrix: {name}")
        if (matrix != design.relations[name]).nnz:
            raise AssertionError(f"HZMB relation does not match its design weights or edges: {name}")
        checked[name] = {"file": filename, **relation_stats(matrix)}
        if checked[name] != relations[name]:
            raise AssertionError(f"HZMB relation summary mismatch: {name}")
        merged = merged.maximum(matrix)
    if prior.dtype != np.float32 or (prior != merged).nnz:
        raise AssertionError("HZMB prior_adj.npz must be the elementwise maximum of its relations")
    return checked


def verify_usgs_river_graph(
    dataset_dir: Path, node_meta: pd.DataFrame, summary: dict, prior: sparse.spmatrix,
) -> dict:
    basins = summary["huc4_basins"]
    if basins != list(USGS_BASINS) or set(node_meta["huc4"]) != set(basins):
        raise AssertionError("USGS must contain both audited HUC4 basins")
    if (
        not node_meta["huc12"].str.fullmatch(r"\d{8}(?:\d{4})?", na=False).all()
        or not node_meta["huc12"].str[:4].eq(node_meta["huc4"]).all()
    ):
        raise AssertionError("USGS station HUC8/HUC12 codes disagree with their HUC4 basin")
    if node_meta["huc4"].value_counts().to_dict() != summary["selected_sites_by_huc4"]:
        raise AssertionError("USGS basin station counts disagree with the summary")

    snaps, edges, export = load_exports(dataset_dir)
    stations = node_meta.rename(columns={"node_id": "site_no"})
    validate_exports(stations[STATION_COLUMNS], snaps, edges, export)
    ordered = snaps.set_index("site_no").loc[node_meta["node_id"]]
    if (
        not np.array_equal(ordered["snap_status"], node_meta["snap_status"])
        or not np.array_equal(ordered["nhdplus_id"], node_meta["nhdplus_id"].fillna(""))
        or not np.allclose(ordered["snap_distance_m"], node_meta["snap_distance_m"], rtol=0, atol=1e-9)
    ):
        raise AssertionError("USGS node metadata disagrees with the station snap export")
    positions = {site: index for index, site in enumerate(node_meta["node_id"])}
    rows = edges["downstream_site_no"].map(positions).to_numpy(dtype=np.int64)
    cols = edges["upstream_site_no"].map(positions).to_numpy(dtype=np.int64)
    expected = sparse.csr_matrix((edges["weight"].to_numpy(dtype=np.float32), (rows, cols)), shape=prior.shape)
    prior = prior.tocsr()
    if (prior != expected).nnz or prior.nnz != len(edges):
        raise AssertionError("USGS weights or row=downstream/column=upstream orientation differ from the export")

    spatial_info = summary["spatial_prior"]
    spatial = sparse.load_npz(dataset_dir / "prior_spatial_knn.npz")
    expected_spatial = spatial_knn_adjacency(
        node_meta["latitude"].to_numpy(dtype=np.float64),
        node_meta["longitude"].to_numpy(dtype=np.float64),
        k=int(spatial_info["k"]), huc_codes=node_meta["huc12"].tolist(),
    )
    if spatial_info["file"] != "prior_spatial_knn.npz" or spatial.shape != prior.shape:
        raise AssertionError("USGS spatial prior file or shape is invalid")
    if (spatial != expected_spatial).nnz:
        raise AssertionError("USGS spatial prior disagrees with the Haversine/HUC8 graph")

    stats = summary["river_graph"]
    if any(stats.get(key) != value for key, value in export.items()):
        raise AssertionError("USGS graph provenance in the summary disagrees with the export")
    isolated = prior.getnnz(axis=0) + prior.getnnz(axis=1) == 0
    components, labels = connected_components(prior, directed=True, connection="weak")
    counts = {
        "directed_edges": prior.nnz,
        "matched_station_count": int(ordered["snap_status"].eq("matched").sum()),
        "isolated_station_count": int(isolated.sum()),
        "weak_components": components,
        "largest_weak_component_station_count": int(np.bincount(labels).max()),
    }
    if any(stats[key] != value for key, value in counts.items()):
        raise AssertionError("USGS graph station, edge or component counts disagree with the summary")
    mean = stats["mean_river_distance_km"]
    if (
        not np.isclose(stats["nonisolated_station_fraction"], (~isolated).mean())
        or (edges.empty and mean is not None)
        or (not edges.empty and (mean is None or not np.isclose(mean, edges["river_distance_km"].mean())))
    ):
        raise AssertionError("USGS river graph mean distance or connectivity disagrees with the summary")
    return stats


def verify_dataset(dataset_dir: Path, chunk_rows: int) -> dict[str, Any]:
    dataset_name = dataset_dir.name
    required_files = {
        "values.npy",
        "mask.npy",
        "timestamps.npy",
        "node_meta.csv",
        "dataset_summary.json",
        "scaler.npz",
    }
    missing_files = sorted(name for name in required_files if not (dataset_dir / name).is_file())
    if missing_files:
        raise AssertionError(f"missing required files: {missing_files}")

    summary = load_summary(dataset_dir / "dataset_summary.json")
    values = np.load(dataset_dir / "values.npy", mmap_mode="r", allow_pickle=False)
    mask = np.load(dataset_dir / "mask.npy", mmap_mode="r", allow_pickle=False)
    timestamps = np.load(dataset_dir / "timestamps.npy", mmap_mode="r", allow_pickle=False)
    node_meta = pd.read_csv(
        dataset_dir / "node_meta.csv", dtype=dict.fromkeys(("node_id", "huc12", "huc4", "nhdplus_id"), str),
    )

    if values.ndim != 2 or values.shape != mask.shape:
        raise AssertionError("values.npy and mask.npy must share shape (T, N)")
    total_steps, node_count = values.shape
    if values.dtype != np.float32:
        raise AssertionError(f"values.npy must be float32, found {values.dtype}")
    if mask.dtype not in (np.dtype(np.uint8), np.dtype(bool)):
        raise AssertionError(f"mask.npy must be uint8 or bool, found {mask.dtype}")
    if timestamps.shape != (total_steps,):
        raise AssertionError("timestamps.npy must have shape (T,)")
    if len(node_meta) != node_count:
        raise AssertionError("node_meta.csv row count must equal N")
    if not REQUIRED_META_COLUMNS.issubset(node_meta.columns):
        missing_columns = sorted(REQUIRED_META_COLUMNS - set(node_meta.columns))
        raise AssertionError(f"node_meta.csv missing columns: {missing_columns}")
    if node_meta["node_id"].duplicated().any():
        raise AssertionError("node_id values must be unique")
    if int(summary["T"]) != total_steps or int(summary["N"]) != node_count:
        raise AssertionError("dataset_summary.json T/N do not match the arrays")
    if summary["dataset_name"] != dataset_name:
        raise AssertionError("dataset_summary.json dataset_name does not match its directory")

    for start in range(0, total_steps, chunk_rows):
        end = min(start + chunk_rows, total_steps)
        value_block = np.asarray(values[start:end])
        mask_block = np.asarray(mask[start:end])
        if not np.isfinite(value_block).all():
            raise AssertionError(f"values contains NaN/Inf in rows {start}:{end}")
        if not np.isin(mask_block, (0, 1)).all():
            raise AssertionError(f"mask is non-binary in rows {start}:{end}")
        if np.any(value_block[mask_block == 0] != 0.0):
            raise AssertionError(f"invalid positions must use 0.0 storage fill in rows {start}:{end}")

    interval_seconds = assert_regular_timestamps(timestamps)
    mask_bool = np.asarray(mask, dtype=bool)
    has_observation = mask_bool.any(axis=0)
    if not has_observation.all():
        raise AssertionError("every retained node must have at least one valid observation")
    derived_arrivals = np.argmax(mask_bool, axis=0).astype(np.int64)
    arrivals = node_meta["arrival_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(arrivals, derived_arrivals):
        raise AssertionError("arrival_idx must equal each node's first mask==1 position")
    if int(summary["max_arrival_idx"]) != int(derived_arrivals.max()):
        raise AssertionError("dataset_summary.json max_arrival_idx does not match the mask")
    for node, arrival in enumerate(arrivals):
        if mask_bool[:arrival, node].any():
            raise AssertionError(f"node {node} has mask==1 before arrival_idx")

    timestamp_strings = np.asarray(timestamps, dtype=str)
    expected_arrival_times = timestamp_strings[arrivals]
    if not np.array_equal(node_meta["arrival_time"].astype(str).to_numpy(), expected_arrival_times):
        raise AssertionError("arrival_time does not match timestamps[arrival_idx]")
    valid_lengths = mask_bool.sum(axis=0).astype(np.int64)
    if not np.array_equal(node_meta["valid_length"].to_numpy(dtype=np.int64), valid_lengths):
        raise AssertionError("valid_length does not match mask sums")
    expected_missing = 1.0 - valid_lengths / (total_steps - arrivals)
    if not np.allclose(
        node_meta["missing_rate_after_arrival"].to_numpy(dtype=float),
        expected_missing,
        rtol=1e-8,
        atol=1e-10,
    ):
        raise AssertionError("missing_rate_after_arrival is inconsistent with mask/arrival_idx")

    group_labels = node_meta["history_group"].astype(str)
    if set(group_labels) != {"early", "mid", "late"}:
        raise AssertionError("history_group must contain early, mid, and late")
    if node_meta.groupby("arrival_idx")["arrival_group"].nunique().max() != 1:
        raise AssertionError("nodes sharing an arrival_idx must not be split across arrival_group")
    group_summary: dict[str, dict[str, float | int]] = {}
    for group in ("early", "mid", "late"):
        group_values = valid_lengths[group_labels.to_numpy() == group]
        group_summary[group] = {
            "nodes": int(group_values.size),
            "valid_length_min": int(group_values.min()),
            "valid_length_median": float(np.median(group_values)),
            "valid_length_max": int(group_values.max()),
        }
    if group_summary["early"]["valid_length_median"] <= group_summary["late"]["valid_length_median"]:
        raise AssertionError("early group must have a longer median valid history than late group")
    group_sizes = [item["nodes"] for item in group_summary.values()]
    if max(group_sizes) - min(group_sizes) > 1:
        raise AssertionError("history evaluation groups must be node-balanced")
    if min(group_sizes) < 15:
        raise AssertionError("each history evaluation group must contain at least 15 nodes")
    arrival_group_counts = {
        group: int((node_meta["arrival_group"].astype(str) == group).sum())
        for group in ("early", "mid", "late")
    }

    splits = summary["splits"]
    train_end = int(splits["train_end"])
    val_start = int(splits.get("val_start", train_end))
    val_end = int(splits["val_end"])
    test_start = int(splits["test_start"])
    test_end = int(splits["test_end"])
    if not (0 < train_end <= val_start < val_end <= test_start < test_end == total_steps):
        raise AssertionError("invalid chronological split indices")
    lookback, horizon = int(summary["lookback"]), int(summary["horizon"])
    if lookback <= 0 or horizon <= 0:
        raise AssertionError("lookback and horizon must be positive")
    if train_end < lookback + horizon or min(val_end - val_start, test_end - test_start) < horizon:
        raise AssertionError("each split must admit at least one complete prediction window")
    if test_start - int(arrivals.max()) < lookback + horizon:
        raise AssertionError("latest arrival must have a lookback-plus-horizon buffer before test_start")
    if np.any(arrivals >= train_end):
        raise AssertionError("every selected node must arrive strictly before train_end")
    required_train = int(summary["eligibility_checks"]["minimum_train_valid_observations"])
    train_valid = mask_bool[:train_end].sum(axis=0)
    if np.any(train_valid < required_train):
        raise AssertionError("one or more nodes lack the required valid training history")
    required_pretest = int(summary["eligibility_checks"]["minimum_pretest_valid_observations"])
    pretest_valid = mask_bool[:test_start].sum(axis=0)
    if np.any(pretest_valid < required_pretest):
        raise AssertionError("one or more nodes lack the required valid pre-test history")
    minimum_test_coverage = float(summary["eligibility_checks"]["minimum_test_coverage"])
    test_coverage = mask_bool[test_start:test_end].mean(axis=0)
    if np.any(test_coverage + 1e-12 < minimum_test_coverage):
        raise AssertionError("one or more nodes fall below minimum test coverage")

    with np.load(dataset_dir / "scaler.npz", allow_pickle=False) as scaler:
        stored_count = np.asarray(scaler["valid_train_observations"], dtype=np.int64)
        stored_mean = np.asarray(scaler["mean"], dtype=np.float64)
        stored_std = np.asarray(scaler["std"], dtype=np.float64)
    actual_count, actual_mean, actual_std = streaming_masked_stats(
        values, mask, train_end, chunk_rows
    )
    expected_shape = (node_count,)
    if stored_count.shape != expected_shape or stored_mean.shape != expected_shape or stored_std.shape != expected_shape:
        raise AssertionError("scaler arrays must each have shape (N,)")
    if not np.array_equal(stored_count, actual_count):
        raise AssertionError("per-node scaler counts are not training mask sums")
    if not np.allclose(stored_mean, actual_mean, rtol=1e-6, atol=1e-7):
        raise AssertionError("stored per-node means are not train-only masked means")
    if not np.allclose(stored_std, actual_std, rtol=1e-6, atol=1e-7):
        raise AssertionError("stored per-node stds are not train-only masked population stds")

    prior_info = summary["prior_adj"]
    usgs_river = dataset_name == "usgs_nhdplus" and prior_info["type"] == USGS_PRIOR_TYPE
    river_stats = None
    if dataset_name == "usgs_nhdplus":
        if usgs_river and not prior_info["available"]:
            raise AssertionError("Combined USGS must declare its directed HR river prior")
        if not usgs_river and (
            summary.get("huc4", "0501") != "0501" or "huc12" not in node_meta
            or not node_meta["huc12"].str.fullmatch(r"0501(?:\d{4}|\d{8})", na=False).all()
        ):
            raise AssertionError("usgs_nhdplus is the Allegheny HUC4 0501 benchmark")
        if not (dataset_dir / "quality_codes.npy").is_file():
            raise AssertionError("USGS quality_codes.npy is missing")
        quality = np.load(dataset_dir / "quality_codes.npy", mmap_mode="r", allow_pickle=False)
        if quality.shape != values.shape or quality.dtype.kind != "U":
            raise AssertionError("USGS quality_codes.npy must be a Unicode array with shape (T, N)")
    prior_path = dataset_dir / "prior_adj.npz"
    verified_relations = {}
    if bool(prior_info["available"]):
        if not prior_path.is_file():
            raise AssertionError("summary declares a prior but prior_adj.npz is missing")
        prior = sparse.load_npz(prior_path)
        if prior.shape != (node_count, node_count):
            raise AssertionError("prior adjacency must have shape (N, N)")
        if not np.isfinite(prior.data).all():
            raise AssertionError("prior adjacency contains NaN/Inf")
        if np.any(prior.diagonal() != 0):
            raise AssertionError("prior adjacency diagonal must be zero")
        if dataset_name == "hzmb" and prior_info["type"] == PRIOR_TYPE:
            verified_relations = verify_hzmb_design_prior(dataset_dir, node_meta, summary, prior)
        if usgs_river:
            river_stats = verify_usgs_river_graph(dataset_dir, node_meta, summary, prior)
        if dataset_name == "london_smart_meters":
            feature_path = dataset_dir / "node_static_features.npy"
            names_path = dataset_dir / "node_static_feature_names.json"
            if not feature_path.is_file() or not names_path.is_file():
                raise AssertionError("London must emit static feature arrays and names")
            static_features = np.load(feature_path, allow_pickle=False)
            if static_features.shape[0] != node_count or not np.isfinite(static_features).all():
                raise AssertionError("London static features must be finite with shape (N, F)")
            degrees = np.diff(prior.indptr)
            configured_k = int(summary["prior_k"])
            if np.any(degrees == 0) or int(degrees.max()) > configured_k:
                raise AssertionError("London attribute graph must be non-isolated and degree-capped by prior_k")
    elif prior_path.exists():
        raise AssertionError("summary declares no prior but prior_adj.npz exists")

    warnings: list[str] = []
    evo_audit = summary.get("leakage_audit") if dataset_name == "evoxxltraffic" else None
    if evo_audit is not None:
        if evo_audit["source_type"] != "official_full_year_prefilled" or not evo_audit["backward_fill_caveat"]:
            raise AssertionError("Evo source must identify the official prefilled-data caveat")
        isolation = evo_audit["evaluation_isolation"]
        if (
            isolation["guard_steps"] != lookback
            or val_start - train_end != lookback
            or test_start - val_end != lookback
            or isolation["val_first_history_start"] != val_start - lookback
            or isolation["test_first_history_start"] != test_start - lookback
        ):
            raise AssertionError("Evo validation and test must have one lookback of split isolation")
        for key in ("train_end", "val_start", "val_end", "test_start"):
            audit = evo_audit["boundary_checks"][key]
            index = int(splits[key])
            if (
                audit["index"] != index
                or audit["left_timestamp"] != timestamp_strings[index - 1]
                or audit["right_timestamp"] != timestamp_strings[index]
            ):
                raise AssertionError(f"Evo boundary audit does not match {key}")
        snapshot_deadline = pd.Timestamp(evo_audit["dated_prior"]["snapshot_deadline"])
        coordinate_dates = pd.to_datetime(node_meta["coordinate_snapshot_date"], errors="raise")
        if (
            coordinate_dates.isna().any()
            or (coordinate_dates > snapshot_deadline).any()
            or snapshot_deadline >= pd.Timestamp(str(timestamp_strings[train_end]))
        ):
            raise AssertionError("Evo graph includes unavailable or post-training coordinates")
        warnings.append(
            "official full-year prefilled continuous benchmark; split isolation is verified, "
            "while the source backward-fill risk and unknown raw mask remain"
        )
    minimum_group_nodes = min(item["nodes"] for item in group_summary.values())
    minimum_arrival_group_nodes = min(arrival_group_counts.values())
    if minimum_arrival_group_nodes < 15:
        warnings.append(
            "true arrival cohorts have fewer than 15 nodes; do not use arrival_group for primary subgroup inference"
        )
    test_buffer_fraction = (test_start - int(arrivals.max())) / total_steps
    if test_buffer_fraction < 0.01:
        warnings.append(
            "latest-arrival-to-test buffer is below 1% of T; this is an aggressive cold-start stress case"
        )

    return {
        "dataset_name": dataset_name,
        "status": "PASS_WITH_WARNINGS" if warnings else "PASS",
        "T": total_steps,
        "N": node_count,
        "frequency": summary["frequency"],
        "interval_seconds": interval_seconds,
        "max_arrival_idx": int(arrivals.max()),
        "max_arrival_fraction": float(arrivals.max() / total_steps),
        "test_start": test_start,
        **({"val_start": val_start, "leakage_audit": evo_audit} if evo_audit is not None else {}),
        "test_buffer_fraction": float(test_buffer_fraction),
        "history_gradient_fraction": float(
            (group_summary["early"]["valid_length_median"] - group_summary["late"]["valid_length_median"])
            / total_steps
        ),
        "minimum_group_fraction": float(minimum_group_nodes / node_count),
        "minimum_arrival_group_nodes": int(minimum_arrival_group_nodes),
        "test_coverage_min": float(test_coverage.min()),
        "pretest_valid_min": int(pretest_valid.min()),
        "has_prior": bool(prior_info["available"]),
        **({"prior_relations": verified_relations} if verified_relations else {}),
        **({"river_graph": river_stats, "selected_sites_by_huc4": summary["selected_sites_by_huc4"]}
           if river_stats is not None else {}),
        "history_groups": group_summary,
        "arrival_group_counts": arrival_group_counts,
        "valid_length_summary": {
            "min": int(valid_lengths.min()),
            "median": float(np.median(valid_lengths)),
            "max": int(valid_lengths.max()),
        },
        "scaler": {
            "method": "per_node_zscore",
            "fit_scope": "per-node training split and mask == 1 only",
            "valid_observations_total": int(actual_count.sum()),
            "valid_observations_min_per_node": int(actual_count.min()),
            "valid_observations_median_per_node": float(np.median(actual_count)),
            "valid_observations_max_per_node": int(actual_count.max()),
        },
        "warnings": warnings,
    }


def inspect_hzmb_reference(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.shape[1] < 2:
        raise AssertionError("HZMB reference must contain one time column and at least one node")
    timestamps = pd.to_datetime(frame.iloc[:, 0], errors="raise")
    nanoseconds = timestamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    differences = np.diff(nanoseconds)
    if differences.size == 0 or np.any(differences <= 0) or not np.all(differences == differences[0]):
        raise AssertionError("HZMB timestamps must be unique, increasing, and regular")
    numeric = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    mask = numeric.notna().to_numpy()
    if not mask.any(axis=0).all():
        raise AssertionError("HZMB contains an all-missing node")
    arrivals = np.argmax(mask, axis=0).astype(np.int64)
    valid_lengths = mask.sum(axis=0).astype(np.int64)
    groups = assign_history_groups(arrivals)
    group_summary: dict[str, dict[str, float | int]] = {}
    for group in ("early", "mid", "late"):
        selected = valid_lengths[groups == group]
        group_summary[group] = {
            "nodes": int(selected.size),
            "valid_length_min": int(selected.min()),
            "valid_length_median": float(np.median(selected)),
            "valid_length_max": int(selected.max()),
        }
    total_steps, node_count = mask.shape
    nominal_test_start = int(total_steps * 0.8)
    test_coverage = mask[nominal_test_start:].mean(axis=0)
    return {
        "source_file": str(path),
        "T": int(total_steps),
        "N": int(node_count),
        "frequency": "1D" if int(differences[0] // 1_000_000_000) == 86400 else "unknown",
        "interval_seconds": int(differences[0] // 1_000_000_000),
        "time_start": str(timestamps.iloc[0].date()),
        "time_end": str(timestamps.iloc[-1].date()),
        "max_arrival_idx": int(arrivals.max()),
        "max_arrival_fraction": float(arrivals.max() / total_steps),
        "nominal_test_start_80pct": nominal_test_start,
        "test_buffer_fraction": float((nominal_test_start - arrivals.max()) / total_steps),
        "history_gradient_fraction": float(
            (group_summary["early"]["valid_length_median"] - group_summary["late"]["valid_length_median"])
            / total_steps
        ),
        "minimum_group_fraction": float(
            min(item["nodes"] for item in group_summary.values()) / node_count
        ),
        "valid_length_min": int(valid_lengths.min()),
        "valid_length_median": float(np.median(valid_lengths)),
        "valid_length_max": int(valid_lengths.max()),
        "missing_fraction_total_grid": float(1.0 - mask.mean()),
        "nominal_test_coverage_min": float(test_coverage.min()),
        "nominal_test_coverage_median": float(np.median(test_coverage)),
        "history_groups": group_summary,
        "note": (
            "HZMB is inspected from the existing raw aligned wide CSV. The 80% test boundary is only a "
            "comparison reference; this script does not create or modify an HZMB processed dataset."
        ),
    }


def build_alignment(hzmb: dict[str, Any], datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for dataset in datasets:
        components = {
            "arrival_fraction_gap": abs(dataset["max_arrival_fraction"] - hzmb["max_arrival_fraction"]),
            "test_buffer_fraction_gap": abs(
                dataset["test_buffer_fraction"] - hzmb["test_buffer_fraction"]
            ),
            "history_gradient_fraction_gap": abs(
                dataset["history_gradient_fraction"] - hzmb["history_gradient_fraction"]
            ),
            "group_balance_fraction_gap": abs(
                dataset["minimum_group_fraction"] - hzmb["minimum_group_fraction"]
            ),
        }
        distance = float(sum(components.values()))
        comparisons.append(
            {
                "dataset_name": dataset["dataset_name"],
                "alignment_distance": distance,
                "components": components,
                "node_count_ratio_to_hzmb": float(dataset["N"] / hzmb["N"]),
                "same_sampling_interval": bool(
                    dataset["interval_seconds"] == hzmb["interval_seconds"]
                ),
                "role": "pending ranking",
            }
        )
    comparisons.sort(key=lambda item: item["alignment_distance"])
    for rank, item in enumerate(comparisons, start=1):
        item["rank"] = rank
        if rank == 1:
            item["role"] = "closest overall structural match to HZMB"
        elif item["alignment_distance"] < 0.45:
            item["role"] = "complementary benchmark with moderate structural difference"
        else:
            item["role"] = "deliberate stress benchmark rather than an HZMB-matched replica"
    return comparisons


def write_alignment_markdown(
    path: Path,
    hzmb: dict[str, Any],
    datasets_by_name: dict[str, dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> None:
    lines = [
        "# HZMB alignment assessment",
        "",
        "The comparison uses dimensionless arrival, test-buffer, history-gradient, and group-balance "
        "statistics. Sampling intervals remain domain-specific by design.",
        "",
        "| Dataset | T | N | Frequency | Latest arrival / T | Test buffer / T | History gradient / T | "
        "Smallest group share | Assessment |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
        (
            f"| HZMB reference | {hzmb['T']} | {hzmb['N']} | {hzmb['frequency']} | "
            f"{hzmb['max_arrival_fraction']:.3f} | {hzmb['test_buffer_fraction']:.3f} | "
            f"{hzmb['history_gradient_fraction']:.3f} | {hzmb['minimum_group_fraction']:.3f} | Reference |"
        ),
    ]
    for comparison in comparisons:
        dataset = datasets_by_name[comparison["dataset_name"]]
        lines.append(
            f"| {dataset['dataset_name']} | {dataset['T']} | {dataset['N']} | {dataset['frequency']} | "
            f"{dataset['max_arrival_fraction']:.3f} | {dataset['test_buffer_fraction']:.3f} | "
            f"{dataset['history_gradient_fraction']:.3f} | {dataset['minimum_group_fraction']:.3f} | "
            f"{comparison['role']} |"
        )
    closest = comparisons[0]["dataset_name"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- **{closest}** is the closest overall structural match under the recorded metrics.",
            "- Domain-native sampling intervals should not be resampled merely to equal HZMB; fair comparison "
            "comes from consistent task semantics, chronological splits, masks, and normalized structural ratios.",
            "- `history_group` is node-balanced by valid-history length for stable long/mid/short-history "
            "evaluation. `arrival_group` separately preserves true, tie-safe early/mid/late arrival cohorts.",
            (
                "- USGS combines Allegheny (0501) and Upper Ohio (0503). Window-start arrivals are "
                "left-censored and remain tied after spatial subsampling. Use the balanced history groups "
                "for primary subgroup comparisons; the observed-arrival cohorts are descriptive."
                if datasets_by_name.get("usgs_nhdplus", {}).get("river_graph")
                else "- The legacy Allegheny-only USGS dataset has too few later arrivals for primary "
                "arrival-cohort inference."
            ),
            "- UCI is now sampled equally from three tie-safe, node-count-optimized real arrival strata and is "
            "aggregated to hourly means.",
            (
                "- EvoXXLTraffic is an official prefilled continuous benchmark. Validation and test anchors "
                "have one lookback of isolation from earlier split targets. The original backward-fill risk "
                "and unknown observation mask still limit causal interpretation."
                if datasets_by_name.get("evoxxltraffic", {}).get("leakage_audit")
                else "- EvoXXLTraffic is hourly with pre-training-end arrivals for all selected nodes."
            ),
            "- No external dataset needs threshold retuning before modeling solely to imitate HZMB. Preserve the "
            "current diversity and use sensitivity experiments if matched arrival ratios are later required.",
            "",
            "## HZMB boundary",
            "",
            "HZMB is now standardized by `preprocess_hzmb.py` and verified under the same tensor, split, mask, "
            "per-node scaler, and prior-adjacency contract. The raw CSV is also audited read-only to confirm that "
            "processed T/N match the source.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify standardized growing-graph datasets and compare them with HZMB."
    )
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument(
        "--hzmb-csv",
        type=Path,
        default=PROJECT_ROOT.parent / "datasets" / "hzmb" / "aligned_absolute_wide_deduplicated.csv",
    )
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--chunk-rows", type=int, default=20_000)
    args = parser.parse_args()
    if args.chunk_rows <= 0:
        raise ValueError("--chunk-rows must be positive")

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for dataset_name in EXPECTED_DATASETS:
        dataset_dir = args.processed_root / dataset_name
        try:
            result = verify_dataset(dataset_dir, args.chunk_rows)
            results.append(result)
            history = result["valid_length_summary"]
            print(
                f"{result['status']:18s} {dataset_name:22s} T={result['T']:6d} N={result['N']:3d} "
                f"history(min/median/max)="
                f"{history['min']}/{history['median']:.1f}/{history['max']}"
            )
            for warning in result["warnings"]:
                print(f"  WARNING: {warning}")
        except Exception as exc:  # keep checking other datasets and report every failure
            failures.append({"dataset_name": dataset_name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {dataset_name}: {type(exc).__name__}: {exc}")

    hzmb_raw: dict[str, Any] | None = None
    comparisons: list[dict[str, Any]] = []
    if args.hzmb_csv.is_file():
        hzmb_raw = inspect_hzmb_reference(args.hzmb_csv)
        if not failures and len(results) == len(EXPECTED_DATASETS):
            hzmb_processed = next(item for item in results if item["dataset_name"] == "hzmb")
            if hzmb_processed["T"] != hzmb_raw["T"] or hzmb_processed["N"] != hzmb_raw["N"]:
                failures.append(
                    {"dataset_name": "hzmb", "error": "processed HZMB T/N differ from the raw reference"}
                )
            else:
                comparisons = build_alignment(
                    hzmb_processed,
                    [item for item in results if item["dataset_name"] != "hzmb"],
                )
    else:
        failures.append({"dataset_name": "HZMB", "error": f"reference CSV not found: {args.hzmb_csv}"})

    args.report_dir.mkdir(parents=True, exist_ok=True)
    has_warnings = any(item["warnings"] for item in results)
    report = {
        "status": "FAIL" if failures else ("PASS_WITH_WARNINGS" if has_warnings else "PASS"),
        "processed_root": str(args.processed_root.resolve()),
        "datasets": results,
        "failures": failures,
        "hzmb_raw_reference": hzmb_raw,
        "hzmb_alignment": comparisons,
    }
    report_path = args.report_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if hzmb_raw is not None and comparisons:
        hzmb_processed = next(item for item in results if item["dataset_name"] == "hzmb")
        write_alignment_markdown(
            args.report_dir / "hzmb_alignment_report.md",
            hzmb_processed,
            {item["dataset_name"]: item for item in results},
            comparisons,
        )
    print(f"Report: {report_path}")
    if failures:
        return 1
    if has_warnings:
        print("All tensor contracts passed with scientific-eligibility warnings; HZMB alignment was generated.")
    else:
        print("All five processed datasets passed; HZMB alignment assessment was generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
