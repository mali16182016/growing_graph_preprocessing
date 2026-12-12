from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_PROCESSED_ROOT,
    assign_arrival_groups,
    load_config,
    save_standard_dataset,
    spatial_knn_adjacency,
)


def read_rdb_files(paths: list[Path]) -> pd.DataFrame:
    records: list[tuple[str, str, float, str]] = []
    for path in paths:
        print(f"Reading {path.name}", flush=True)
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.startswith("USGS\t"):
                    continue
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) < 5:
                    continue
                try:
                    value = float(fields[3])
                except ValueError:
                    value = np.nan
                records.append((fields[1], fields[2], value, fields[4]))
    frame = pd.DataFrame(records, columns=["site_no", "date", "discharge", "qualifier"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["site_no", "date"]).drop_duplicates(["site_no", "date"], keep="last")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess USGS daily discharge with an NHDPlus-compatible prior.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    common = config["common"]
    cfg = config["usgs_nhdplus"]
    root = args.datasets_root / "usgs_nhdplus"
    rdb_files = sorted((root / "streamflow").glob("*.rdb"))
    observations = read_rdb_files(rdb_files)
    pre1990_sites = set(observations.loc[observations["date"] < pd.Timestamp("1990-01-01"), "site_no"])
    post1990_sites = set(observations.loc[observations["date"] >= pd.Timestamp("1990-01-01"), "site_no"])
    cross_window_sites = pre1990_sites & post1990_sites
    station_meta = pd.read_csv(
        root / "station_metadata" / "upper_ohio_0501_daily_discharge_series_inventory.csv",
        dtype={"site_no": str, "huc12": str},
    ).drop_duplicates("site_no")
    station_meta["site_no"] = station_meta["site_no"].astype(str)

    # A common daily grid is defined over the main acquisition window. Historical-only
    # retired sites remain in raw data but cannot be jointly evaluated in a 2025 test window.
    main = observations[observations["date"] >= pd.Timestamp("1990-01-01")].copy()
    grid_start = pd.Timestamp("1990-01-01")
    grid_end = pd.Timestamp("2025-12-31")
    dates = pd.date_range(grid_start, grid_end, freq="1D")
    total_steps = len(dates)
    train_end = int(total_steps * float(common["split_ratios"][0]))
    test_start = int(total_steps * sum(map(float, common["split_ratios"][:2])))
    lookback = int(cfg["lookback"])
    horizon = int(cfg["horizon"])

    stats = main.groupby("site_no").agg(
        first=("date", "min"),
        last=("date", "max"),
        valid=("discharge", "count"),
    )
    test = main[main["date"] >= dates[test_start]].groupby("site_no")["discharge"].count()
    expected_test = total_steps - test_start
    stats["test_coverage"] = test.reindex(stats.index, fill_value=0) / expected_test
    stats["arrival_idx"] = (stats["first"] - grid_start).dt.days
    pretest = main[main["date"] < dates[test_start]].groupby("site_no")["discharge"].count()
    stats["pretest_valid"] = pretest.reindex(stats.index, fill_value=0)

    train = main[main["date"] < dates[train_end]]
    train_valid = train.groupby("site_no")["discharge"].count().reindex(stats.index, fill_value=0)
    stats["train_valid"] = train_valid
    train_std = train.groupby("site_no")["discharge"].std().reindex(stats.index, fill_value=0.0)
    stats["train_std"] = train_std
    eligible = stats[
        (stats["arrival_idx"] < train_end)
        & (stats["train_valid"] >= lookback)
        & (stats["pretest_valid"] >= lookback)
        & (stats["test_coverage"] >= float(cfg["minimum_test_coverage"]))
        & (stats["last"] >= grid_end - pd.Timedelta(days=31))
        & (stats["train_std"] > 1e-8)
    ].copy()
    if len(eligible) < int(cfg["minimum_nodes"]):
        raise RuntimeError(
            f"Only {len(eligible)} USGS sites pass leakage-safe coverage checks; "
            f"minimum is {cfg['minimum_nodes']}"
        )
    node_ids = sorted(eligible.index.astype(str).tolist(), key=lambda node: (eligible.loc[node, "first"], node))
    selected_arrivals = eligible.loc[node_ids, "arrival_idx"].to_numpy(dtype=np.int64)
    selected_arrival_groups = assign_arrival_groups(selected_arrivals)
    selected_arrival_group_counts = {
        label: int(np.sum(selected_arrival_groups == label)) for label in ("early", "mid", "late")
    }
    arrival_inference_eligible = min(selected_arrival_group_counts.values()) >= 15
    node_index = {node: index for index, node in enumerate(node_ids)}
    selected_obs = main[main["site_no"].isin(node_ids)].copy()
    row_index = (selected_obs["date"] - grid_start).dt.days.to_numpy(dtype=np.int64)
    col_index = selected_obs["site_no"].map(node_index).to_numpy(dtype=np.int64)
    numeric = selected_obs["discharge"].to_numpy(dtype=np.float32)
    finite = np.isfinite(numeric)
    values = np.zeros((total_steps, len(node_ids)), dtype=np.float32)
    mask = np.zeros((total_steps, len(node_ids)), dtype=np.uint8)
    values[row_index[finite], col_index[finite]] = numeric[finite]
    mask[row_index[finite], col_index[finite]] = 1
    quality = np.full((total_steps, len(node_ids)), "", dtype="<U8")
    quality[row_index, col_index] = selected_obs["qualifier"].astype(str).to_numpy()
    timestamps = dates.to_numpy(dtype="datetime64[D]").astype(str)

    meta = station_meta.set_index("site_no").loc[node_ids].reset_index()
    prior = spatial_knn_adjacency(
        meta["latitude"].to_numpy(dtype=np.float64),
        meta["longitude"].to_numpy(dtype=np.float64),
        k=int(cfg["spatial_k"]),
        huc_codes=meta["huc12"].astype(str).tolist(),
    )
    extra = pd.DataFrame(
        {
            "station_name": meta["name"].astype(str),
            "latitude": meta["latitude"],
            "longitude": meta["longitude"],
            "huc12": meta["huc12"].astype(str),
            "drainage_area": meta["drainage_area"],
            "metadata_series_begin": meta["begin"].astype(str),
            "metadata_series_end": meta["end"].astype(str),
            "observed_in_training": eligible.loc[node_ids, "arrival_idx"].to_numpy() < train_end,
            "arrival_rule": "first_valid_discharge_in_1990_2025_modeling_window",
        }
    )
    output_dir = args.output_root / "usgs_nhdplus"
    summary = save_standard_dataset(
        dataset_name="usgs_nhdplus",
        output_dir=output_dir,
        values=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=node_ids,
        frequency="1D",
        lookback=lookback,
        horizon=horizon,
        split_ratios=common["split_ratios"],
        minimum_test_coverage=float(cfg["minimum_test_coverage"]),
        minimum_pretest_valid=lookback,
        minimum_train_valid=lookback,
        prior_adj=prior,
        prior_type="spatial_haversine_knn_with_HUC8_bonus",
        node_extra=extra,
        summary_extra={
            "source_sites": int(observations["site_no"].nunique()),
            "pre1990_sites": int(len(pre1990_sites)),
            "post1990_sites": int(len(post1990_sites)),
            "sites_spanning_pre_and_post_1990": int(len(cross_window_sites)),
            "selected_sites": int(len(node_ids)),
            "modeling_window": [str(grid_start.date()), str(grid_end.date())],
            "selection_rule": (
                "sufficient pre-test observations, >= configured test coverage, observations continuing to the "
                "final month, arrival before train_end, at least one lookback of valid training history, and "
                "non-constant training values"
            ),
            "arrival_semantics": (
                "arrival_idx is the first valid discharge within the local 1990-2025 modeling window; "
                "metadata_series_begin is retained separately because the acquisition window left-censors older sites"
            ),
            "arrival_group_evaluation": {
                "eligible_for_primary_subgroup_inference": bool(arrival_inference_eligible),
                "minimum_recommended_nodes_per_group": 15,
                "actual_group_counts": selected_arrival_group_counts,
                "limitation": (
                    "The local pre-1990 RDB files contain retired stations only and have zero site overlap with "
                    "the stations observed through the 2025 test period. Moving grid_start earlier cannot recover "
                    "true pre-1990 arrivals for test-eligible stations; additional historical downloads or a "
                    "broader basin are required."
                ),
            },
            "quality_flags_file": "quality_codes.npy",
            "nhdplus_topology_status": (
                "Matching NHDPlus FileGDB is present, but the active Python environment has no FileGDB reader. "
                "The emitted prior is a real coordinate/HUC spatial prior, not a fabricated river edge set."
            ),
            "has_prior": True,
        },
    )
    np.save(output_dir / "quality_codes.npy", quality, allow_pickle=False)
    print(f"Wrote USGS processed dataset: T={summary['T']}, N={summary['N']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

