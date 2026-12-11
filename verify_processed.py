from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from utils import DEFAULT_PROCESSED_ROOT, PROJECT_ROOT, assign_history_groups


EXPECTED_DATASETS = (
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
    "history_group",
}


def streaming_masked_stats(
    values: np.ndarray,
    mask: np.ndarray,
    stop: int,
    chunk_rows: int,
) -> tuple[int, float, float]:
    """Population mean/std over values[:stop][mask == 1], without a large copy."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for start in range(0, stop, chunk_rows):
        end = min(start + chunk_rows, stop)
        block_values = np.asarray(values[start:end])
        block_mask = np.asarray(mask[start:end], dtype=bool)
        valid = block_values[block_mask].astype(np.float64, copy=False)
        if valid.size == 0:
            continue
        block_count = int(valid.size)
        block_mean = float(valid.mean())
        block_m2 = float(np.square(valid - block_mean).sum())
        if count == 0:
            count, mean, m2 = block_count, block_mean, block_m2
            continue
        delta = block_mean - mean
        combined = count + block_count
        m2 += block_m2 + delta * delta * count * block_count / combined
        mean += delta * block_count / combined
        count = combined
    if count == 0:
        raise AssertionError("training split has no valid observations")
    return count, mean, math.sqrt(m2 / count)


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
    node_meta = pd.read_csv(dataset_dir / "node_meta.csv", dtype={"node_id": str})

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
    if node_meta.groupby("arrival_idx")["history_group"].nunique().max() != 1:
        raise AssertionError("nodes sharing an arrival_idx must not be split across history groups")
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

    splits = summary["splits"]
    train_end = int(splits["train_end"])
    test_start = int(splits["test_start"])
    test_end = int(splits["test_end"])
    if not (0 < train_end < test_start < test_end == total_steps):
        raise AssertionError("invalid chronological split indices")
    if int(arrivals.max()) >= test_start:
        raise AssertionError("latest arrival must be strictly earlier than test_start")
    required_pretest = int(summary["eligibility_checks"]["minimum_pretest_valid_observations"])
    pretest_valid = mask_bool[:test_start].sum(axis=0)
    if np.any(pretest_valid < required_pretest):
        raise AssertionError("one or more nodes lack the required valid pre-test history")
    minimum_test_coverage = float(summary["eligibility_checks"]["minimum_test_coverage"])
    test_coverage = mask_bool[test_start:test_end].mean(axis=0)
    if np.any(test_coverage + 1e-12 < minimum_test_coverage):
        raise AssertionError("one or more nodes fall below minimum test coverage")

    with np.load(dataset_dir / "scaler.npz", allow_pickle=False) as scaler:
        stored_count = int(scaler["valid_train_observations"])
        stored_mean = float(scaler["mean"])
        stored_std = float(scaler["std"])
    actual_count, actual_mean, actual_std = streaming_masked_stats(
        values, mask, train_end, chunk_rows
    )
    if stored_count != actual_count:
        raise AssertionError("scaler valid_train_observations is not training mask.sum()")
    if not np.isclose(stored_mean, actual_mean, rtol=1e-7, atol=1e-7):
        raise AssertionError("stored scaler mean is not the train-only masked mean")
    if not np.isclose(stored_std, actual_std, rtol=1e-7, atol=1e-7):
        raise AssertionError("stored scaler std is not the train-only masked population std")

    prior_info = summary["prior_adj"]
    prior_path = dataset_dir / "prior_adj.npz"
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
    elif prior_path.exists():
        raise AssertionError("summary declares no prior but prior_adj.npz exists")

    warnings: list[str] = []
    minimum_group_nodes = min(item["nodes"] for item in group_summary.values())
    if minimum_group_nodes < 3:
        warnings.append(
            "at least one history group has fewer than 3 nodes; subgroup metrics will be unstable"
        )
    test_buffer_fraction = (test_start - int(arrivals.max())) / total_steps
    if test_buffer_fraction < 0.01:
        warnings.append(
            "latest-arrival-to-test buffer is below 1% of T; this is an aggressive cold-start stress case"
        )

    return {
        "dataset_name": dataset_name,
        "status": "PASS",
        "T": total_steps,
        "N": node_count,
        "frequency": summary["frequency"],
        "interval_seconds": interval_seconds,
        "max_arrival_idx": int(arrivals.max()),
        "max_arrival_fraction": float(arrivals.max() / total_steps),
        "test_start": test_start,
        "test_buffer_fraction": float(test_buffer_fraction),
        "history_gradient_fraction": float(
            (group_summary["early"]["valid_length_median"] - group_summary["late"]["valid_length_median"])
            / total_steps
        ),
        "minimum_group_fraction": float(minimum_group_nodes / node_count),
        "test_coverage_min": float(test_coverage.min()),
        "pretest_valid_min": int(pretest_valid.min()),
        "has_prior": bool(prior_info["available"]),
        "history_groups": group_summary,
        "valid_length_summary": {
            "min": int(valid_lengths.min()),
            "median": float(np.median(valid_lengths)),
            "max": int(valid_lengths.max()),
        },
        "scaler": {
            "fit_scope": "training split and mask == 1 only",
            "valid_observations": actual_count,
            "mean": actual_mean,
            "std": actual_std,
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
            "- EvoXXLTraffic's very short latest-arrival-to-test buffer is intentionally an aggressive cold-start "
            "stress condition, not a defect to hide.",
            "- UCI and USGS have naturally imbalanced arrival cohorts. Report per-group node counts beside metrics; "
            "USGS late-group results in particular should be treated as descriptive because the raw acquisition "
            "window is left-censored at 1990.",
            "- No external dataset needs threshold retuning before modeling solely to imitate HZMB. Preserve the "
            "current diversity and use sensitivity experiments if matched arrival ratios are later required.",
            "",
            "## HZMB boundary",
            "",
            "HZMB currently has no standardized `dataset_summary.json`. Its values above were derived read-only "
            "from `aligned_absolute_wide_deduplicated.csv` with a nominal 80% test boundary. HZMB still needs its "
            "own leakage-safe preprocessing before a final model-ready equivalence claim.",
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
                f"PASS {dataset_name:22s} T={result['T']:6d} N={result['N']:3d} "
                f"history(min/median/max)="
                f"{history['min']}/{history['median']:.1f}/{history['max']}"
            )
            for warning in result["warnings"]:
                print(f"  WARNING: {warning}")
        except Exception as exc:  # keep checking other datasets and report every failure
            failures.append({"dataset_name": dataset_name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {dataset_name}: {type(exc).__name__}: {exc}")

    hzmb: dict[str, Any] | None = None
    comparisons: list[dict[str, Any]] = []
    if args.hzmb_csv.is_file():
        hzmb = inspect_hzmb_reference(args.hzmb_csv)
        if not failures and len(results) == len(EXPECTED_DATASETS):
            comparisons = build_alignment(hzmb, results)
    else:
        failures.append({"dataset_name": "HZMB", "error": f"reference CSV not found: {args.hzmb_csv}"})

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS" if not failures else "FAIL",
        "processed_root": str(args.processed_root.resolve()),
        "datasets": results,
        "failures": failures,
        "hzmb_reference": hzmb,
        "hzmb_alignment": comparisons,
    }
    report_path = args.report_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if hzmb is not None and comparisons:
        write_alignment_markdown(
            args.report_dir / "hzmb_alignment_report.md",
            hzmb,
            {item["dataset_name"]: item for item in results},
            comparisons,
        )
    print(f"Report: {report_path}")
    if failures:
        return 1
    print("All four processed datasets passed; HZMB alignment assessment was generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
