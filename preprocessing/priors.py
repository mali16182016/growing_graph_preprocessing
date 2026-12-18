"""Static relations only. Never pass observations or eligibility to this module."""
import gzip
import heapq
import json
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


NODE_PATTERN = re.compile(r"E([1-9]\d*)S([1-8])")
SEGMENT_LENGTH_M = 22.5
JOINT_GAP_M = 1.0
REGIME_MAX_DEGREE = 4


def design_position(node_id: str) -> tuple[int, int]:
    if node_id == "CW1":
        return 0, 1
    if node_id == "CE1":
        return 34, 1
    match = NODE_PATTERN.fullmatch(node_id)
    if match and int(match[1]) <= 33:
        return int(match[1]), int(match[2])
    raise ValueError(f"Unrecognized HZMB design node: {node_id}")


def foundation_regime(element: int, segment: int) -> str:
    position = element, segment
    if element in (0, 34):
        return "cut_and_cover"
    if position <= (1, 2) or position >= (33, 5):
        return "near_island_grouting"
    if position <= (6, 2) or position >= (30, 4):
        return "transition_scp"
    return "middle_direct"


def symmetric_adjacency(node_count: int, edges: list[tuple[int, int, float]]) -> sparse.csr_matrix:
    rows, columns, weights = [], [], []
    for left, right, weight in edges:
        rows.extend((left, right))
        columns.extend((right, left))
        weights.extend((weight, weight))
    return sparse.csr_matrix(
        (weights, (rows, columns)), shape=(node_count, node_count), dtype=np.float64,
    )


def build_design_prior(node_ids: list[str]):
    positions = [design_position(node_id) for node_id in node_ids]
    if positions != sorted(set(positions)) or {element for element, _ in positions} != set(range(35)):
        raise ValueError("HZMB requires ordered, unique nodes covering CW1, elements E1-E33, and CE1")
    by_element: dict[int, list[int]] = {element: [] for element in range(35)}
    for index, (element, _) in enumerate(positions):
        by_element[element].append(index)
    node_count = len(positions)
    chainage = np.zeros(node_count, dtype=np.float64)
    for index, ((left_element, left_segment), (right_element, right_segment)) in enumerate(
        zip(positions, positions[1:]), start=1,
    ):
        distance = (right_segment - left_segment) * SEGMENT_LENGTH_M if left_element == right_element else JOINT_GAP_M
        chainage[index] = chainage[index - 1] + distance
    regimes = [foundation_regime(*position) for position in positions]
    alignment = [
        "island_cc" if element in (0, 34) else "straight" if element <= 27 else "curved"
        for element, _ in positions
    ]
    attributes = [
        {
            "foundation_regime": regime,
            "alignment": line,
            "estimated_chainage_m": float(distance),
        }
        for regime, line, distance in zip(regimes, alignment, chainage)
    ]
    joint_edges = [(by_element[e][-1], by_element[e + 1][0], 1.0) for e in range(34)]
    intra_edges = []
    for element in range(1, 34):
        indices = by_element[element]
        if len(indices) >= 2:
            left, right = indices[0], indices[-1]
            delta = positions[right][1] - positions[left][1]
            intra_edges.append((left, right, min(0.8, 0.5 * 7.0 / delta)))

    # Greedy same-foundation links exclude joints and intra pairs. Break ties in design order.
    physical_pairs = {(left, right) for left, right, _ in joint_edges + intra_edges}
    distances = [
        (chainage[right] - chainage[left], left, right)
        for left in range(node_count) for right in range(left + 1, node_count)
    ]
    scale = float(np.median([distance for distance, _, _ in distances if distance > 0]))
    candidates = sorted(
        (distance, left, right) for distance, left, right in distances
        if regimes[left] == regimes[right] and (left, right) not in physical_pairs
    )
    degrees = np.zeros(node_count, dtype=np.int64)
    regime_edges = []
    for distance, left, right in candidates:
        if degrees[left] < REGIME_MAX_DEGREE and degrees[right] < REGIME_MAX_DEGREE:
            regime_edges.append((left, right, 0.3 * np.exp(-distance / scale)))
            degrees[left] += 1
            degrees[right] += 1
    relations = {
        "joint_adj": symmetric_adjacency(node_count, joint_edges),
        "intra_element_adj": symmetric_adjacency(node_count, intra_edges),
        "regime_adj": symmetric_adjacency(node_count, regime_edges),
    }
    return attributes, relations, scale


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
            from_huc != to_huc or source == target or source != source_id or target != target_id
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
    import geopandas as gpd
    import pyogrio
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
            "filegdb": path.relative_to(dataset_root).as_posix(), "flowline_crs": str(reach.crs),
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


def haversine_distance_matrix(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    lat = np.radians(np.asarray(latitudes, dtype=np.float64))
    lon = np.radians(np.asarray(longitudes, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geographic(root, source_entry, ids, threshold):
    district = "PEMS03"
    source_year = int(source_entry["year"])
    anchor = pd.Timestamp(source_entry["start"]).normalize()
    coordinates_path = root / "coordinates" / f"coordinates_{district}.csv.gz"
    with gzip.open(coordinates_path, "rt", encoding="utf-8") as handle:
        coordinate_history = pd.read_csv(handle)
    coordinates = coordinate_history.loc[coordinate_history["year"] == source_year].set_index("sensor_id")
    if not coordinates.index.is_unique or set(coordinates.index) != set(map(int, source_entry["sensor_ids"])):
        raise ValueError("Dated coordinates do not match the training-year sensor catalog")
    snapshot = pd.to_datetime(coordinates["dated_snapshot"], errors="coerce")
    available = (
        snapshot.notna() & (snapshot <= anchor)
        & coordinates["dated_lat"].between(-90, 90) & coordinates["dated_lon"].between(-180, 180)
    )
    # Freeze the kernel scale on the last catalog start strictly inside A.
    reference = coordinates.loc[available]
    distances = haversine_distance_matrix(
        reference["dated_lat"].to_numpy(), reference["dated_lon"].to_numpy(),
    )
    sigma = float(distances[distances > 0].std())
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Dated coordinate reference has no usable distance scale")
    historical = coordinate_history.loc[coordinate_history["year"] <= source_year].copy()
    historical["dated_snapshot"] = pd.to_datetime(historical["dated_snapshot"], errors="coerce")
    historical = historical.loc[
        historical["dated_snapshot"].notna() & (historical["dated_snapshot"] <= anchor)
        & historical["dated_lat"].between(-90, 90) & historical["dated_lon"].between(-180, 180)
    ]
    by_sensor = historical.sort_values("year").drop_duplicates("sensor_id", keep="last").set_index("sensor_id")
    selected_ids = [int(i) for i in ids if int(i) in by_sensor.index]
    selected = by_sensor.loc[selected_ids]
    distances = haversine_distance_matrix(selected["dated_lat"].to_numpy(), selected["dated_lon"].to_numpy())
    weights = np.exp(-np.square(distances / sigma))
    weights[weights < threshold] = 0.0
    np.fill_diagonal(weights, 0.0)
    return selected, weights, sigma, str(anchor.date())


RULE = "At t use V_t={i: any M[s,i]=1 for s<=t}; keep only E intersect (V_t x V_t) before normalization or messaging. No future nodes."


def induced_edges(mask, t, edge_index):
    """Pass only the authorized mask prefix. Return visible columns and edge selector."""
    if not 0 <= t < len(mask):
        raise ValueError("Invalid prefix")
    seen = mask[:t+1].any(axis=0)
    u, v = edge_index
    return np.flatnonzero(seen), seen[u] & seen[v]


def build_prior(name, source_dir, ids, config):
    """Map engineering order back to immutable global columns. No time series input."""
    ids = list(ids)
    index = {key: j for j, key in enumerate(ids)}
    n = len(ids)
    params = config["prior_parameters"]
    if name == "hzmb" and params != dict(segment_m=SEGMENT_LENGTH_M, joint_m=JOINT_GAP_M, degree=REGIME_MAX_DEGREE):
        raise ValueError("Unexpected design parameters")
    attrs = {}
    channels = {}
    info = dict(files=[], rule="No physical topology supplied; control", weight=None)
    if name == "hzmb":
        ordered = []
        for key in ids:
            try:
                pos = design_position(key)
            except ValueError:
                continue
            ordered.append((pos, key))
        ordered.sort()
        if ordered:
            keys = [key for _, key in ordered]
            records, matrices, scale = build_design_prior(keys)
            cols = np.array([index[k] for k in keys])
            for ((e, s), key), record in zip(ordered, records):
                attrs[key] = dict(record, element=e, segment=s)
            for label, matrix in matrices.items():
                coo = matrix.tocoo()
                channels[label] = cols[coo.row], cols[coo.col], coo.data
            info = dict(files=["aligned_absolute_wide_deduplicated.csv (header only)"],
                        rule="Adjacent ends; within-element extremes; nearest same foundation excluding both, degree <=4",
                        weight="1; min(.8,3.5/delta_segment); .3 exp(-distance/median_positive_distance)",
                        scale_m=scale)
        else:
            info["rule"] = "No recognized design IDs"
    elif name == "usgs_nhdplus":
        paths = sorted(source_dir.glob("*/station_metadata/*inventory.csv"))
        data = pd.concat(pd.read_csv(p, dtype=str, usecols=["site_no", "huc12", "latitude", "longitude"])
                         for p in paths)
        data["huc4"] = data.huc12.str[:4]
        stations = data.loc[data.site_no.isin(ids), STATION_COLUMNS].drop_duplicates().copy()
        stations = stations.astype({"latitude": float, "longitude": float})
        snaps, edges, info = extract_graph(source_dir, stations, params["snap_m"], params["trace_km"])
        info.update(files=[p.relative_to(source_dir).as_posix() for p in paths] +
                    [b["filegdb"] for b in info["basins"].values()],
                    rule="Direction 709 within HUC4, upstream to first downstream gauge per branch",
                    weight="exp(-km/median_km), else 1 for degenerate scale")
        for row in snaps.to_dict("records"):
            if row["snap_status"] != "matched":
                row["reach_offset_km"] = None
            attrs[row["site_no"]] = row
        # Receiver rows in a message matrix become target indices in source-first COO.
        channels["downstream"] = (edges.upstream_site_no.map(index), edges.downstream_site_no.map(index),
                                  edges.weight)
    elif name == "evoxxltraffic":
        catalog = "full_year/catalog.json"
        coords = "coordinates/coordinates_PEMS03.csv.gz"
        if (source_dir / coords).is_file():
            entries = json.loads((source_dir / catalog).read_bytes())["entries"]
            end = pd.Timestamp(config["start"]) + pd.Timedelta(hours=config["bounds"][1])
            entry = max((x for x in entries if x["district"] == "PEMS03" and pd.Timestamp(x["start"]) < end),
                        key=lambda x: x["year"])
            selected, weights, sigma, deadline = geographic(source_dir, entry, ids, params["threshold"])
            for i, row in selected.iterrows():
                attrs[str(i)] = dict(lat=float(row.dated_lat), lon=float(row.dated_lon),
                                     snapshot=str(row.dated_snapshot.date()), year=int(row.year))
            cols = np.array([index[str(i)] for i in selected.index], dtype=np.int64)
            u, v = np.nonzero(weights)
            channels["proximity"] = cols[u], cols[v], weights[u, v]
            info = dict(files=[catalog, coords], rule="Latest valid dated PEMS03 coordinate by catalog anchor",
                        snapshot_deadline=deadline, sigma_km=sigma, weight="exp(-(haversine_km/sigma_km)^2) >= .1")
        else:
            info["rule"] = "Missing " + coords
    info["parameters"] = params
    records = [dict(attrs.get(k, {}), id=k, mapped=k in attrs and attrs[k].get("snap_status","matched") == "matched")
               for k in ids]
    mapped = sum(r["mapped"] for r in records)
    counts = {k: len(x[0]) for k, x in channels.items()}
    description = dict(description=config["prior"], prior_kind=config["prior_kind"] if channels else "none",
                       has_physical_prior=bool(channels), not_used_in_main_v2_selector=True,
                       directed=(name == "usgs_nhdplus") if channels else None, channels=list(channels),
                       node_count=n, mapped_node_count=mapped, unmapped_node_count=n-mapped,
                       isolated_node_count=n, edge_counts=dict(total=sum(counts.values()), by_channel=counts),
                       construction_principles=info, online_induced_subgraph_rule=RULE)
    result = dict(description=description)
    if channels:
        u, v, w = (np.concatenate(x) for x in zip(*channels.values()))
        c = np.repeat(np.arange(len(channels), dtype=np.int64), list(counts.values()))
        order = np.lexsort((v, u, c))
        ij = np.array([u[order], v[order]], dtype=np.int64)
        description["isolated_node_count"] -= np.unique(ij).size
        result.update(attrs=records, edges=dict(edge_index=ij, edge_weight=w[order].astype(np.float64),
                      edge_channel=c[order], channel_names=np.array(list(channels))))
    return result
