"""Snap selected USGS gauges and trace NHDPlus HR downstream station edges."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import DEFAULT_DATASETS_ROOT, load_config


BASINS = {"0501": "allegheny_0501", "0503": "upper_ohio_0503"}
PRIOR_TYPE = "nhdplus_hr_directed_river_network"
STATION_COLUMNS = ["site_no", "huc4", "latitude", "longitude"]
EDGE_COLUMNS = [
    "upstream_site_no", "downstream_site_no", "upstream_reach_id", "downstream_reach_id",
    "upstream_huc4", "downstream_huc4", "river_distance_km", "weight",
]
OFFSET_EPSILON_KM = 1e-9


def matching_flow_links(
    flow_table: pd.DataFrame, reach_huc4: dict[int, str],
) -> tuple[dict[int, list[int]], dict[str, int]]:
    """Accept only documented flowing links with both HR IDs and VPUs matched."""
    links: dict[int, set[int]] = defaultdict(set)
    rejected = cross_boundary = 0
    within = flow_table.loc[
        flow_table["Direction"].eq(709), ["FromNHDPID", "ToNHDPID", "FromVPUID", "ToVPUID"]
    ]
    for source_id, target_id, from_huc, to_huc in within.itertuples(index=False, name=None):
        if pd.isna(source_id) or pd.isna(target_id):
            rejected += 1
            continue
        source, target = int(source_id), int(target_id)
        if (
            source == target or source != source_id or target != target_id
            or source not in reach_huc4 or target not in reach_huc4
            or str(from_huc) != reach_huc4[source] or str(to_huc) != reach_huc4[target]
        ):
            rejected += 1
            continue
        if target not in links[source]:
            links[source].add(target)
            cross_boundary += int(from_huc != to_huc)
    return {source: sorted(targets) for source, targets in links.items()}, {
        "valid_flowing_reach_links": sum(map(len, links.values())),
        "excluded_flowing_rows_without_matching_hr_endpoints": rejected,
        "cross_huc4_reach_links": cross_boundary,
    }


def downstream_stations(
    origin: int, origin_offset_km: float, reach_lengths: dict[int, float],
    downstream: dict[int, list[int]], stations_by_reach: dict[int, list[tuple[float, str]]],
    trace_limit_km: float,
) -> dict[str, float]:
    """Find the first gauge on each flowing branch and keep its shortest distance."""
    queue = [(0.0, origin)]
    best = {origin: 0.0}
    targets: dict[str, float] = {}
    while queue:
        distance_in, reach_id = heapq.heappop(queue)
        if distance_in != best[reach_id]:
            continue
        offset = origin_offset_km if reach_id == origin else 0.0
        gauges = stations_by_reach.get(reach_id, [])
        if reach_id == origin:
            gauges = [(pos, site) for pos, site in gauges if pos > offset + OFFSET_EPSILON_KM]
        if gauges:
            first = gauges[0][0]
            travel = max(distance_in + first - offset, 0.0)
            if travel <= trace_limit_km:
                for pos, site in gauges:
                    if pos > first + OFFSET_EPSILON_KM:
                        break
                    targets[site] = min(travel, targets.get(site, math.inf))
            continue
        distance_out = distance_in + reach_lengths[reach_id] - offset
        if distance_out <= trace_limit_km:
            for next_reach in downstream.get(reach_id, []):
                if distance_out < best.get(next_reach, math.inf):
                    best[next_reach] = distance_out
                    heapq.heappush(queue, (distance_out, next_reach))
    return targets


def snap_stations(stations: pd.DataFrame, reaches, maximum_m: float) -> pd.DataFrame:
    import geopandas as gpd
    from shapely import line_merge
    from shapely.strtree import STRtree

    # Both NAD83 flowlines and WGS84 gauges are transformed to a local metric CRS.
    metric_crs = "EPSG:32617"
    lines = reaches.to_crs(metric_crs)
    gauges = gpd.GeoDataFrame(
        stations, geometry=gpd.points_from_xy(stations["longitude"], stations["latitude"]), crs="EPSG:4326",
    ).to_crs(metric_crs)
    snapshots = []
    for huc4, group in gauges.groupby("huc4", sort=True):
        candidate = lines.loc[lines["VPUID"].eq(huc4)].copy()
        candidate["geometry"] = [
            line_merge(geometry, directed=True)
            if geometry is not None and geometry.geom_type == "MultiLineString" else geometry
            for geometry in candidate.geometry
        ]
        candidate = candidate[
            candidate.geometry.geom_type.eq("LineString") & ~candidate.geometry.is_empty
            & candidate.geometry.length.gt(0)
        ].sort_values("NHDPlusID").reset_index(drop=True)
        if candidate.empty:
            raise ValueError(f"No oriented NHDFlowline geometry is available for HUC4 {huc4}")
        pairs, distances = STRtree(candidate.geometry.to_numpy()).query_nearest(
            group.geometry.to_numpy(), return_distance=True, all_matches=True,
        )
        nearest = {}
        for (point_index, line_index), distance in zip(pairs.T, distances):
            key = int(point_index)
            option = (float(distance), int(candidate.iloc[line_index]["NHDPlusID"]), int(line_index))
            nearest[key] = min(option, nearest.get(key, option))
        for point_index, (_, gauge) in enumerate(group.iterrows()):
            distance, nearest_id, index = nearest[point_index]
            matched = distance <= maximum_m
            if not matched:
                warnings.warn(
                    f"Gauge {gauge.site_no} nearest oriented reach {nearest_id} is {distance:.0f} m away; "
                    "retaining the gauge without a river snap",
                    stacklevel=2,
                )
            reach = candidate.iloc[index]
            along_km = (
                float(reach.geometry.project(gauge.geometry, normalized=True) * reach["LengthKM"])
                if matched else float("nan")
            )
            snapshots.append({
                **{column: gauge[column] for column in STATION_COLUMNS},
                "nhdplus_id": str(nearest_id) if matched else "",
                "nearest_nhdplus_id": str(nearest_id),
                "permanent_identifier": reach["Permanent_Identifier"] if matched else "",
                "snap_distance_m": distance,
                "reach_offset_km": along_km,
                "snap_status": "matched" if matched else "too_far",
            })
    return pd.DataFrame(snapshots)


def extract_graph(
    dataset_root: Path, stations: pd.DataFrame, maximum_snap_m: float, trace_limit_km: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    try:
        import geopandas as gpd
        import pyogrio
    except ImportError as exc:
        raise RuntimeError(
            "NHDPlus HR extraction requires pyogrio, geopandas and Shapely 2. "
            "Run python -m preprocessing_support.extract_usgs_river_graph in the subsidence Conda environment, "
            "then give preprocess_usgs_nhdplus.py --river-graph-dir."
        ) from exc
    if not (math.isfinite(maximum_snap_m) and maximum_snap_m > 0 and math.isfinite(trace_limit_km) and trace_limit_km > 0):
        raise ValueError("Snap and trace limits must be finite and positive")
    if stations["site_no"].duplicated().any() or not stations["huc4"].isin(BASINS).all():
        raise ValueError("River graph stations require unique IDs and an audited basin code")
    reaches, flows, inputs = [], [], {}
    for huc4, basin in BASINS.items():
        path = dataset_root / basin / "hydrography" / "extracted" / f"NHDPLUS_H_{huc4}_HU4_GDB.gdb"
        if not path.is_dir():
            raise FileNotFoundError(f"Required NHDPlus HR FileGDB is missing: {path}")
        boundary = pyogrio.read_dataframe(path, layer="WBDHU4", columns=["HUC4"], read_geometry=False)
        if set(boundary["HUC4"]) != {huc4}:
            raise ValueError(f"FileGDB watershed boundary does not match HUC4 {huc4}")
        reach = pyogrio.read_dataframe(
            path, layer="NHDFlowline", force_2d=True,
            columns=["NHDPlusID", "Permanent_Identifier", "LengthKM", "VPUID", "InNetwork", "FlowDir", "Enabled"],
        )
        flags = ["InNetwork", "FlowDir", "Enabled"]
        reach = reach.loc[reach[flags].eq(1).all(axis=1)].drop(columns=flags)
        if (
            reach.empty or reach.crs is None or not reach["VPUID"].eq(huc4).all()
            or not np.isfinite(reach["NHDPlusID"]).all()
            or not reach["NHDPlusID"].gt(0).all()
            or not (reach["NHDPlusID"] % 1 == 0).all()
            or not np.isfinite(reach["LengthKM"]).all() or not reach["LengthKM"].gt(0).all()
        ):
            raise ValueError(f"Invalid oriented HR reaches in HUC4 {huc4}")
        reach["NHDPlusID"] = reach["NHDPlusID"].astype(np.int64)
        flow = pyogrio.read_dataframe(path, layer="NHDPlusFlow", read_geometry=False)
        inputs[huc4] = {
            "filegdb": str(path), "flowline_crs": str(reach.crs),
            "oriented_in_network_reaches": len(reach), "flow_table_rows": len(flow),
        }
        reaches.append(reach)
        flows.append(flow)
    network = gpd.GeoDataFrame(pd.concat(reaches, ignore_index=True), crs=reaches[0].crs)
    if network["NHDPlusID"].duplicated().any():
        raise ValueError("Duplicate NHDPlusID across the two HR products")
    reach_huc4 = dict(zip(network["NHDPlusID"], network["VPUID"]))
    reach_lengths = dict(zip(network["NHDPlusID"], network["LengthKM"]))
    downstream, link_counts = matching_flow_links(pd.concat(flows, ignore_index=True), reach_huc4)
    snaps = snap_stations(stations, network, maximum_snap_m)
    mapped = snaps.loc[snaps["snap_status"].eq("matched")].set_index("site_no")
    stations_by_reach = defaultdict(list)
    for site, row in mapped.iterrows():
        stations_by_reach[int(row.nhdplus_id)].append((float(row.reach_offset_km), site))
    for gauges in stations_by_reach.values():
        gauges.sort()

    edges = []
    for site, row in mapped.iterrows():
        for target, distance in downstream_stations(
            int(row.nhdplus_id), float(row.reach_offset_km), reach_lengths,
            downstream, stations_by_reach, trace_limit_km,
        ).items():
            edges.append({
                "upstream_site_no": site, "downstream_site_no": target,
                "upstream_reach_id": row.nhdplus_id, "downstream_reach_id": mapped.at[target, "nhdplus_id"],
                "upstream_huc4": row.huc4, "downstream_huc4": mapped.at[target, "huc4"],
                "river_distance_km": distance,
            })
    table = pd.DataFrame(edges, columns=EDGE_COLUMNS[:-1])
    scale = float(table["river_distance_km"].median()) if not table.empty else None
    table["weight"] = np.exp(-table["river_distance_km"] / scale) if scale and scale > 0 else 1.0
    info = {
        "source": PRIOR_TYPE, "basins": inputs, "projected_snap_crs": "EPSG:32617",
        "maximum_snap_distance_m": maximum_snap_m, "maximum_trace_distance_km": trace_limit_km,
        "weight_scale_km": scale, **link_counts,
        "cross_huc4_station_edges": int((table["upstream_huc4"] != table["downstream_huc4"]).sum()),
        "distance_method": "NHDFlowline.LengthKM for intervening HR reaches with fractional lengths at snapped endpoints",
        "trace_method": "shortest along flowing HR links with first downstream monitoring station stopping each branch",
    }
    return snaps, table, info


def save_exports(directory: Path, snaps: pd.DataFrame, edges: pd.DataFrame, info: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    snaps.to_csv(directory / "station_reach_matches.csv", index=False)
    edges.to_csv(directory / "river_edges.csv", index=False)
    (directory / "river_graph_metadata.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def load_exports(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    snaps = pd.read_csv(
        directory / "station_reach_matches.csv",
        dtype={key: str for key in ("site_no", "huc4", "nhdplus_id", "nearest_nhdplus_id")},
        keep_default_na=False,
    )
    edges = pd.read_csv(
        directory / "river_edges.csv",
        dtype={**dict.fromkeys(EDGE_COLUMNS[:-2], str), **dict.fromkeys(EDGE_COLUMNS[-2:], np.float64)},
    )
    info = json.loads((directory / "river_graph_metadata.json").read_text(encoding="utf-8"))
    return snaps, edges, info


def validate_exports(stations: pd.DataFrame, snaps: pd.DataFrame, edges: pd.DataFrame, info: dict) -> None:
    if info["source"] != PRIOR_TYPE or set(info["basins"]) != set(BASINS):
        raise ValueError("Expected the audited two-basin HR export")
    expected = stations.set_index("site_no")
    observed = snaps.set_index("site_no")
    if not observed.index.is_unique or set(observed.index) != set(expected.index):
        raise ValueError("The river export must match the complete selected station set")
    observed = observed.loc[expected.index]
    if (
        not observed["huc4"].eq(expected["huc4"]).all()
        or not np.allclose(observed[["latitude", "longitude"]], expected[["latitude", "longitude"]],
                           rtol=0, atol=1e-9)
    ):
        raise ValueError("Station coordinates or HUC4 disagree with the river export")
    maximum_snap_m = float(info["maximum_snap_distance_m"])
    if not np.isfinite(observed["snap_distance_m"]).all() or not observed["snap_distance_m"].ge(0).all():
        raise ValueError("Nonfinite or negative station snap distance")
    matched = observed["snap_status"].eq("matched")
    if (
        not observed["snap_status"].isin(["matched", "too_far"]).all()
        or not np.array_equal(matched.to_numpy(), observed["snap_distance_m"].le(maximum_snap_m).to_numpy())
        or (observed.loc[~matched, "nhdplus_id"] != "").any()
        or not observed.loc[matched, "nhdplus_id"].astype(str).str.fullmatch(r"[1-9]\d*").all()
    ):
        raise ValueError("Station snap status disagrees with its distance or HR reach ID")
    reached = observed.loc[matched]
    for direction in ("upstream", "downstream"):
        if (
            not edges[f"{direction}_site_no"].map(reached["nhdplus_id"]).eq(edges[f"{direction}_reach_id"]).all()
            or not edges[f"{direction}_site_no"].map(reached["huc4"]).eq(edges[f"{direction}_huc4"]).all()
        ):
            raise ValueError(f"The {direction} edge endpoint is inconsistent with its exported reach or basin")
    if (
        edges.duplicated(["upstream_site_no", "downstream_site_no"]).any()
        or edges["upstream_site_no"].eq(edges["downstream_site_no"]).any()
        or not np.isfinite(edges[["river_distance_km", "weight"]]).all().all()
        or not edges["river_distance_km"].between(0, float(info["maximum_trace_distance_km"])).all()
    ):
        raise ValueError("River edges contain duplicates, self-loops or out-of-range distances")
    scale = info["weight_scale_km"]
    if not edges.empty:
        distance = edges["river_distance_km"]
        if scale is None or not math.isclose(float(scale), float(distance.median()), abs_tol=1e-12):
            raise ValueError("River weight scale must be the median river distance")
        weights = np.exp(-distance / scale) if scale > 0 else np.ones(len(edges))
        if not np.allclose(edges["weight"], weights, rtol=1e-10, atol=1e-14):
            raise ValueError("River edge weights do not match the exponential distance decay")
    elif scale is not None:
        raise ValueError("An empty river graph has no distance scale")
    cross_edges = edges["upstream_huc4"].ne(edges["downstream_huc4"])
    if int(cross_edges.sum()) != info["cross_huc4_station_edges"] or (cross_edges.any() and not info["cross_huc4_reach_links"]):
        raise ValueError("Cross-HUC station edges disagree with exported HR connectivity")


def main() -> int:
    from preprocess_usgs_nhdplus import prepare_station_pool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--keep-all-eligible", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    raw = args.datasets_root / "usgs_nhdplus"
    pool = prepare_station_pool(raw, config, keep_all=args.keep_all_eligible)
    cfg = config["usgs_nhdplus"]
    snaps, edges, info = extract_graph(
        raw, pool.metadata[STATION_COLUMNS], float(cfg.get("maximum_snap_distance_m", 2000)),
        float(cfg.get("maximum_trace_distance_km", 1500)),
    )
    save_exports(args.output_dir, snaps, edges, info)
    print(f"Exported {len(edges)} directed river edges for {len(snaps)} stations to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
