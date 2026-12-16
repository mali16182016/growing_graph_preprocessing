from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from preprocessing_support.extract_usgs_river_graph import (
    PRIOR_TYPE, STATION_COLUMNS, extract_graph, load_exports, save_exports, validate_exports,
)
from preprocessing_support.usgs_observations import (
    GRID_END, GRID_START, read_upper_ohio, require_station_huc, select_usgs_sites,
)
from preprocessing_support.usgs_raw_paths import allegheny_raw_inputs
from preprocessing_support.utils import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_PROCESSED_ROOT,
    assign_arrival_groups,
    haversine_distance_matrix,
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


@dataclass(frozen=True)
class StationPool:
    observations: pd.DataFrame
    eligible: pd.DataFrame
    metadata: pd.DataFrame
    splits: dict[str, int]
    source_info: dict


def unique_station_metadata(inventory: pd.DataFrame, huc4: str) -> pd.DataFrame:
    require_station_huc(inventory, huc4)
    inventory = inventory.copy()
    if inventory["site_no"].isna().any():
        raise ValueError(f"Missing site number in HUC4 {huc4}")
    for column in ("latitude", "longitude", "drainage_area"):
        inventory[column] = pd.to_numeric(inventory[column], errors="raise").astype(np.float64)
    if not (inventory["latitude"].between(-90, 90) & inventory["longitude"].between(-180, 180)).all():
        raise ValueError(f"Invalid station coordinates in HUC4 {huc4}")
    identity = ["huc12", "longitude", "latitude"]
    if inventory.groupby("site_no")[identity].nunique(dropna=False).gt(1).any().any():
        raise ValueError(f"Competing station locations or HUCs for a site in {huc4}")
    bounds = inventory.assign(
        begin=pd.to_datetime(inventory["begin"], format="mixed", utc=True, errors="coerce"),
        end=pd.to_datetime(inventory["end"], format="mixed", utc=True, errors="coerce"),
    ).groupby("site_no").agg(metadata_series_begin=("begin", "min"), metadata_series_end=("end", "max"),
                             metadata_series_count=("site_no", "size"))
    columns = ["site_no", "name", "latitude", "longitude", "huc12", "drainage_area"]
    distinct = inventory[columns].drop_duplicates("site_no").set_index("site_no").join(bounds)
    distinct["huc4"] = huc4
    return distinct


def reduce_old_cohort(eligible: pd.DataFrame, station_meta: pd.DataFrame, minimum_nodes: int) -> list[str]:
    """Keep every later arrival and spread the retained left-censored sites spatially."""
    old = sorted(eligible.index[eligible["arrival_idx"].eq(0)])
    later = sorted(eligible.index[eligible["arrival_idx"].ne(0)])
    # Aim for one third old stations, while honoring the minimum total sample size.
    old_target = min(len(old), max(minimum_nodes - len(later), (len(later) + 1) // 2))
    if old_target == len(old):
        return old + later
    candidates = old + later
    coordinates = station_meta.loc[candidates]
    distances = haversine_distance_matrix(coordinates["latitude"], coordinates["longitude"])
    nearest = distances[len(old):, :len(old)].min(axis=0) if later else distances[:, :len(old)].mean(axis=0)
    selected = []
    for _ in range(old_target):
        best = int(np.argmax(nearest))
        selected.append(old[best])
        nearest = np.minimum(nearest, distances[best, :len(old)])
        nearest[best] = -np.inf
    return selected + later


def prepare_station_pool(raw: Path, config: dict, *, keep_all: bool = False) -> StationPool:
    cfg = config["usgs_nhdplus"]
    _, rdb_files, station_path = allegheny_raw_inputs(raw)
    rdb = read_rdb_files(rdb_files)
    rdb["approval_status"] = ""
    allegheny = unique_station_metadata(pd.read_csv(station_path, dtype={"site_no": str, "huc12": str}), "0501")
    upper, upper_inventory, upper_file_count = read_upper_ohio(raw / "upper_ohio_0503", include_qualifier=True)
    upper_ohio = unique_station_metadata(upper_inventory, "0503")
    overlap = allegheny.index.intersection(upper_ohio.index)
    if len(overlap):
        raise ValueError(f"Ambiguous stations assigned to two HUC4 regions: {overlap.tolist()}")
    station_meta = pd.concat((allegheny, upper_ohio))
    for observations, inventory in ((rdb, allegheny), (upper, upper_ohio)):
        unknown = set(observations["site_no"]) - set(inventory.index)
        if unknown:
            raise ValueError(f"Streamflow contains sites absent from its basin inventory: {sorted(unknown)}")
    observations = pd.concat((rdb, upper), ignore_index=True)
    if observations.duplicated(["site_no", "date"]).any():
        raise ValueError("Unexpected competing daily discharge records in the combined station set")
    main, eligible, splits = select_usgs_sites(observations, cfg, config["common"]["split_ratios"])
    minimum_nodes = int(cfg["minimum_nodes"])
    if len(eligible) < minimum_nodes:
        raise RuntimeError(f"Only {len(eligible)} USGS stations satisfy coverage; minimum is {minimum_nodes}")
    node_ids = eligible.index.tolist() if keep_all else reduce_old_cohort(eligible, station_meta, minimum_nodes)
    node_ids.sort(key=lambda site: (eligible.at[site, "arrival_idx"], site))
    pre = set(observations.loc[observations["date"].lt(GRID_START), "site_no"])
    post = set(main["site_no"])
    counts = lambda sites: {huc4: int(station_meta.loc[sites, "huc4"].eq(huc4).sum()) for huc4 in ("0501", "0503")}
    return StationPool(main, eligible.loc[node_ids], station_meta.loc[node_ids].reset_index(), splits, {
        "source_files_by_huc4": {"0501": len(rdb_files), "0503": upper_file_count},
        "source_sites_by_huc4": {"0501": int(rdb["site_no"].nunique()), "0503": int(upper["site_no"].nunique())},
        "source_sites": int(observations["site_no"].nunique()),
        "pre1990_sites": len(pre), "post1990_sites": len(post), "sites_spanning_pre_and_post_1990": len(pre & post),
        "eligible_sites_before_downsampling": len(eligible),
        "eligible_sites_by_huc4": counts(eligible.index),
        "selected_sites_by_huc4": counts(node_ids),
        "left_censored_sites_before_downsampling": int(eligible["arrival_idx"].eq(0).sum()),
        "left_censored_sites_selected": int(eligible.loc[node_ids, "arrival_idx"].eq(0).sum()),
        "later_arrival_sites_selected": int(eligible.loc[node_ids, "arrival_idx"].gt(0).sum()),
        "cohort_selection": "all eligible stations" if keep_all else "keep all later arrivals and farthest-first subsample window-start sites",
    })


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess the combined USGS 0501/0503 directed river benchmark.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--river-graph-dir", type=Path, help="Reuse an HR export produced for this exact station selection")
    parser.add_argument("--keep-all-eligible", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    common, cfg = config["common"], config["usgs_nhdplus"]
    raw = args.datasets_root / "usgs_nhdplus"
    pool = prepare_station_pool(raw, config, keep_all=args.keep_all_eligible)
    main, eligible, splits, meta = pool.observations, pool.eligible, pool.splits, pool.metadata
    grid_start, grid_end = GRID_START, GRID_END
    dates = pd.date_range(grid_start, grid_end, freq="1D")
    total_steps = len(dates)
    train_end = splits["train_end"]
    lookback = int(cfg["lookback"])
    horizon = int(cfg["horizon"])

    node_ids = meta["site_no"].tolist()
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
    qualifiers = selected_obs["qualifier"].fillna("").astype(str)
    approval = selected_obs["approval_status"].fillna("").astype(str)
    quality_text = (qualifiers + "|" + approval).str.strip("|")
    quality = np.full((total_steps, len(node_ids)), "", dtype=f"<U{max(8, int(quality_text.str.len().max()))}")
    quality[row_index, col_index] = quality_text.to_numpy()
    timestamps = dates.to_numpy(dtype="datetime64[D]").astype(str)

    spatial_prior = spatial_knn_adjacency(
        meta["latitude"].to_numpy(dtype=np.float64),
        meta["longitude"].to_numpy(dtype=np.float64),
        k=int(cfg["spatial_k"]),
        huc_codes=meta["huc12"].astype(str).tolist(),
    )
    if args.river_graph_dir:
        snaps, edges, graph_info = load_exports(args.river_graph_dir)
    else:
        snaps, edges, graph_info = extract_graph(
            raw, meta[STATION_COLUMNS], float(cfg.get("maximum_snap_distance_m", 2000)),
            float(cfg.get("maximum_trace_distance_km", 1500)),
        )
    validate_exports(meta[STATION_COLUMNS], snaps, edges, graph_info)
    ordered_snaps = snaps.set_index("site_no").loc[node_ids]
    # The forecasting layer uses row=receiver and column=message source.
    prior = sparse.csr_matrix(
        (edges["weight"].to_numpy(dtype=np.float32),
         (edges["downstream_site_no"].map(node_index).to_numpy(dtype=np.int64),
          edges["upstream_site_no"].map(node_index).to_numpy(dtype=np.int64))),
        shape=(len(node_ids), len(node_ids)), dtype=np.float32,
    )
    isolated = (prior.getnnz(axis=0) + prior.getnnz(axis=1)) == 0
    weak_count, labels = connected_components(prior, directed=True, connection="weak")
    river_stats = {
        **graph_info,
        "matrix_orientation": "row=downstream_receiver; column=upstream_source",
        "edges_file": "river_edges.csv", "snap_file": "station_reach_matches.csv",
        "directed_edges": int(prior.nnz),
        "matched_station_count": int(ordered_snaps["snap_status"].eq("matched").sum()),
        "isolated_station_count": int(isolated.sum()),
        "nonisolated_station_fraction": float((~isolated).mean()),
        "weak_components": int(weak_count),
        "largest_weak_component_station_count": int(np.bincount(labels).max()),
        "mean_river_distance_km": float(edges["river_distance_km"].mean()) if not edges.empty else None,
    }
    extra = pd.DataFrame(
        {
            "station_name": meta["name"].astype(str),
            "latitude": meta["latitude"],
            "longitude": meta["longitude"],
            "huc12": meta["huc12"].astype(str),
            "huc4": meta["huc4"],
            "drainage_area": meta["drainage_area"],
            "metadata_series_begin": meta["metadata_series_begin"].astype(str),
            "metadata_series_end": meta["metadata_series_end"].astype(str),
            "metadata_series_count": meta["metadata_series_count"],
            "nhdplus_id": ordered_snaps["nhdplus_id"].to_numpy(),
            "snap_distance_m": ordered_snaps["snap_distance_m"].to_numpy(),
            "snap_status": ordered_snaps["snap_status"].to_numpy(),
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
        prior_type=PRIOR_TYPE,
        node_extra=extra,
        summary_extra={
            "huc4_basins": ["0501", "0503"],
            "basin_name": "Allegheny and Upper Ohio",
            **pool.source_info,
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
                    "Window-start ties are left-censored and remain unsplit. Subsampling cannot create "
                    "additional distinct post-1990 arrivals."
                ),
            },
            "quality_flags_file": "quality_codes.npy",
            "quality_flags_encoding": "qualifier|approval_status when both are available",
            "river_graph": river_stats,
            "spatial_prior": {"file": "prior_spatial_knn.npz", "type": "spatial_haversine_knn_with_HUC8_bonus",
                              "k": int(cfg["spatial_k"])},
            "has_prior": True,
        },
    )
    np.save(output_dir / "quality_codes.npy", quality, allow_pickle=False)
    sparse.save_npz(output_dir / "prior_spatial_knn.npz", spatial_prior)
    save_exports(output_dir, snaps, edges, graph_info)
    print(f"Wrote USGS processed dataset: T={summary['T']}, N={summary['N']}")
    print(f"Selected stations by HUC4: {pool.source_info['selected_sites_by_huc4']}")
    print(f"Arrival groups: {selected_arrival_group_counts}")
    print(f"River edges: {river_stats['directed_edges']}, nonisolated: {river_stats['nonisolated_station_fraction']:.1%}, "
          f"mean river distance in km: {river_stats['mean_river_distance_km']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

