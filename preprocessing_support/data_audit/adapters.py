"""Dataset-specific inspection. Results are evidence, without preprocessing."""

from __future__ import annotations

import csv
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from inspect_raw_data import parse_usgs_rdb
from ..usgs_observations import GRID_END, GRID_START, require_station_huc

from .config import Target, USGS_SUBSETS
from .readers import numeric_npz_prefix, read_json, safe_npz_array, table_profile
from .statistics import LongStatistics, wide_statistics


def item(status: str, paths=(), detail: str = "", method: str = "local file inspection") -> dict:
    return {"status": status, "paths": [str(path) for path in paths], "detail": detail, "method": method}


def gap(category: str, item_name: str, impact: str, action: str, *, priority="medium",
        download=False, derivable=False) -> dict:
    return {
        "gap_category": category, "missing_or_unverified_item": item_name, "research_impact": impact,
        "priority": priority, "recommended_action": action, "requires_additional_download": download,
        "derivable_from_existing_data": derivable,
    }


def profile_for(target: Target, inventory: dict, path: Path, settings: dict) -> dict:
    cached = inventory["profiles"].get(path.relative_to(target.root).as_posix(), {})
    return cached if "columns" in cached else table_profile(path, settings["sample_rows"])


def size_hint(profile: dict, names: tuple[str, ...]) -> list | None:
    arrays = profile.get("arrays", {})
    return next((arrays[name]["shape"] for name in names if name in arrays), None)


def sample_cache_masks(path: Path, arrays: dict, budget: int) -> dict | None:
    keys = ("y", "x", "observed", "available")
    if not set(keys) <= arrays.keys() or any(arrays[key]["object_dtype"] or arrays[key]["fortran_order"] for key in keys):
        return None
    sampled = {key: numeric_npz_prefix(path, key, 4096, budget // 4) for key in keys}
    if any(values is None for values in sampled.values()):
        return None
    count = min(map(len, sampled.values()))
    if not count:
        return None
    y, x, observed, available = [sampled[key][:count] for key in keys]
    return {
        "flattened_prefix_items": count,
        "binary_observed_prefix": bool(np.isin(observed, [0, 1]).all()),
        "binary_available_prefix": bool(np.isin(available, [0, 1]).all()),
        "observed_target_prefix_count": int((observed == 1).sum()),
        "available_input_prefix_count": int((available == 1).sum()),
        "nonfinite_observed_target_prefix": int((~np.isfinite(y) & (observed == 1)).sum()),
        "nonfinite_available_input_prefix": int((~np.isfinite(x) & (available == 1)).sum()),
    }


def inspect_evo(target: Target, inventory: dict, settings: dict) -> dict:
    root = target.root
    catalog_path = root / "full_year" / "catalog.json"
    if not catalog_path.is_file():
        candidates = [root / row["relative_path"] for row in inventory["files"]
                      if row["relative_path"].startswith("caches/") and row["file_name"] == "data.npz"]
        return {
            "requirements": {"D1": item("PARTIAL" if candidates else "MISSING", candidates[:1], "Yearly catalog unavailable")},
            "growth": "UNVERIFIED", "limitations": ["No full-year catalog was located."],
            "gaps": [gap("B", "Full-year node catalog", "Yearly node continuity is unverifiable",
                         "Recover the matching catalog and versions.", download=True)],
        }
    entries = read_json(catalog_path, settings["max_metadata_bytes"])["entries"]
    if not entries:
        raise ValueError("Empty EvoXXLTraffic catalog")
    profiles = inventory["profiles"]
    present = {row["relative_path"] for row in inventory["files"] if row["readability_status"] == "PRESENT"}
    annual = []
    previous: dict[str, set] = defaultdict(set)
    cumulative: dict[str, set] = defaultdict(set)
    seen_tasks = set()
    detailed = settings["mode"] == "detailed"
    sampled_districts = set()
    warnings = []
    for entry in sorted(entries, key=lambda row: (row["district"], row["year"])):
        district, year = entry["district"], int(entry["year"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", district) or (district, year) in seen_tasks:
            raise ValueError(f"Invalid or repeated district/year {district}/{year}")
        seen_tasks.add((district, year))
        full_name = entry["file"].replace("\\", "/")
        graph_name = entry["graph"].replace("\\", "/")
        start = datetime.fromisoformat(entry["start"])
        interval = int(entry["interval_minutes"])
        slots, count = int(entry["slots"]), int(entry["sensors"])
        ids = set(entry["sensor_ids"])
        if slots < 1 or interval < 1 or len(ids) != count or len(entry["sensor_ids"]) != count:
            raise ValueError(f"Invalid sensor catalog or time grid for {district}/{year}")
        first = ids - cumulative[district]
        returned = (ids & cumulative[district]) - previous[district]
        absent = previous[district] - ids
        newly_observed = ids - previous[district]
        cumulative[district].update(ids)
        previous[district] = ids
        relative = f"caches/{district.lower()}/{year}"
        cn, gn = f"{relative}/data.npz", f"{relative}/graph.npz"
        cache, cache_graph = profiles.get(cn, {}), profiles.get(gn, {})
        y = size_hint(cache, ("y", "target", "targets"))
        x = size_hint(cache, ("x", "inputs"))
        observed = size_hint(cache, ("observed", "target_mask", "y_mask"))
        available = size_hint(cache, ("available", "input_mask", "x_mask"))
        declared_graph = size_hint(cache_graph, ("x", "adj", "adjacency"))
        mask_match = y is not None and x is not None and observed == y and available == x
        order, bounds, time_axis, mask_content = "UNVERIFIED", None, None, None
        if cn in present and gn in present:
            ids_data = cache.get("arrays", {}).get("sensor_ids")
            ids_graph = cache_graph.get("arrays", {}).get("sensor_ids")
            try:
                if ids_data and ids_graph:
                    a = safe_npz_array(root / cn, "sensor_ids", ids_data, settings["max_array_bytes"])
                    b = safe_npz_array(root / gn, "sensor_ids", ids_graph, settings["max_array_bytes"])
                    if a is not None and b is not None:
                        order = "MATCH" if (
                            y and a.ndim == 1 and y[-1] == a.size and declared_graph == [a.size, a.size]
                            and np.array_equal(a, b) and len(set(a.tolist())) == a.size
                            and list(a) == entry["sensor_ids"]
                        ) else "MISMATCH"
                if header := cache.get("arrays", {}).get("bounds"):
                    array = safe_npz_array(root / cn, "bounds", header, settings["max_array_bytes"])
                    bounds = array.tolist() if array is not None else None
                if detailed or not any(task["cache_time_axis"] for task in annual):
                    if header := cache.get("arrays", {}).get("timestamps"):
                        array = safe_npz_array(root / cn, "timestamps", header, settings["max_array_bytes"])
                        if array is not None and array.ndim == 1 and array.size and np.issubdtype(array.dtype, np.integer):
                            time_axis = {
                                "start": datetime.fromtimestamp(int(array[0]), timezone.utc).isoformat(),
                                "end": datetime.fromtimestamp(int(array[-1]), timezone.utc).isoformat(),
                                "regular_at_catalog_interval": bool(np.all(np.diff(array) == interval * 60)),
                                "length_matches_targets": bool(y) and len(array) == y[0],
                            }
                if detailed and district not in sampled_districts and mask_match:
                    mask_content = sample_cache_masks(root / cn, cache["arrays"], settings["max_array_bytes"])
                    if mask_content:
                        sampled_districts.add(district)
            except (OSError, OverflowError, ValueError, KeyError, EOFError, csv.Error, zipfile.BadZipFile) as exc:
                warnings.append(f"{cn}: {type(exc).__name__}: {exc}")
        valid_bounds = (
            isinstance(bounds, list) and len(bounds) == 4 and all(isinstance(i, int) for i in bounds)
            and bounds[0] == 0 and all(a < b for a, b in zip(bounds, bounds[1:]))
            and bool(y) and bounds[-1] == y[0]
        )
        annual.append({
            "district": district, "year": year, "nodes": count, "steps": slots,
            "start": start.isoformat(), "end": (start + timedelta(minutes=interval * (slots - 1))).isoformat(),
            "interval_minutes": interval, "new_since_previous_catalog": len(newly_observed),
            "first_ever_in_catalog": len(first), "returning": len(returned),
            "absent_from_current_catalog": len(absent), "cumulative_nodes": len(cumulative[district]),
            "full_data": full_name, "full_graph": graph_name,
            "full_data_shape_matches": full_name in present and size_hint(profiles.get(full_name, {}), ("x", "y")) == [slots, count],
            "full_graph_shape_matches": graph_name in present and size_hint(profiles.get(graph_name, {}), ("x", "adj")) == [count, count],
            "cache_data": cn if cn in present else None, "cache_graph": gn if gn in present else None,
            "cache_shapes": {"target": y, "input": x, "observed": observed, "available": available},
            "cache_mask_shapes_match": mask_match, "cache_node_order": order,
            "cache_official_bounds": bounds, "cache_bounds_valid": valid_bounds, "cache_time_axis": time_axis,
            "cache_mask_content_sample": mask_content,
        })
    caches = [task for task in annual if task["cache_data"]]
    compatible = [task for task in caches if task["cache_mask_shapes_match"]
                  and task["cache_node_order"] == "MATCH" and task["cache_bounds_valid"]]
    evidence_task = compatible[0] if compatible else annual[0]
    doc = root / "README.md"
    documentation = doc.read_text(encoding="utf-8")[:settings["max_metadata_bytes"]] if doc.is_file() and doc.stat().st_size <= settings["max_metadata_bytes"] else ""
    documented_backfill = "backward-filled" in documentation.lower() or "backward filling" in documentation.lower()
    source_path = root / (evidence_task["cache_data"] or evidence_task["full_data"])
    complete_graph = sum(t["full_data_shape_matches"] and t["full_graph_shape_matches"] for t in annual)
    return {
        "facts": {
            "annual_catalogs": len(annual), "districts": len(cumulative),
            "full_data_and_graph_shape_matches": complete_graph, "cache_tasks_found": len(caches),
            "cache_tasks_passing_mask_order_and_bounds_checks": len(compatible),
            "time_axes_read": sum(task["cache_time_axis"] is not None for task in annual),
            "districts_with_mask_value_samples": len(sampled_districts),
            "coordinates_files": sum(row["relative_path"].startswith("coordinates/") for row in inventory["files"]),
            "metadata_snapshot_files": sum(row["relative_path"].startswith("metadata_snapshots/") for row in inventory["files"]),
            "documented_full_year_backfill": documented_backfill, "district_years": annual,
        },
        "requirements": {
            "D1": item("PRESENT" if compatible or complete_graph else "PARTIAL", [source_path], f"{len(compatible)} corrected cache tasks passed structural checks"),
            "D2": item("PRESENT", [catalog_path], f"Persistent catalog IDs across {len(annual)} district-years"),
            "D3": item("PRESENT" if compatible else "PARTIAL", [source_path, catalog_path],
                       "Target observation and input availability masks are verifiable in corrected tasks. Full-year filled values lack raw observation masks."),
            "D4": item("PARTIAL", [catalog_path], "Annual snapshot entry, absence and return are observable at catalog granularity."),
            "D5": item("PRESENT" if any(row["relative_path"].startswith("coordinates/") for row in inventory["files"]) else "MISSING",
                       [root / "coordinates"] if (root / "coordinates").is_dir() else [], "Coordinate snapshots need time-of-availability alignment."),
            "D6": item("PRESENT" if compatible or complete_graph else "PARTIAL", [root / (evidence_task["cache_graph"] or evidence_task["full_graph"])],
                       f"{len(compatible)} corrected caches explicitly match graph and catalog node order. Full-year graph order relies on publisher catalog documentation."),
        },
        "growth": "ANNUAL_CATALOG_EVOLUTION",
        "warnings": warnings,
        "limitations": [
            "Catalog first appearance is annual evidence, with installation dates unavailable from the catalogs.",
            "Corrected caches cover yearly task windows. Consecutive years can have unsampled gaps.",
            "Full-year filled arrays carry information-leakage risk from documented backward fill." if documented_backfill
            else "The full-year fill protocol could not be verified from local documentation.",
        ],
        "action": "Use corrected cache tasks for annual inductive graph growth. Recover source masks and causal covariates for a continuous raw protocol.",
        "gaps": [
            gap("D", "Annual catalog granularity and full-year fill", "Restricts installation and continuous forecasting claims",
                "Use annual entry claims and audited masked intervals."),
            gap("A", "Full-year observation provenance", "Causal continuous evaluation needs raw record availability",
                "Obtain source records if a continuous protocol is required.", priority="high", download=True),
        ],
        "protocols": {"inductive": "CONDITIONALLY_READY", "continuous": "NOT_READY",
                      "evidence_scope": "All catalog and mask/order headers; timestamp arrays sampled in quick mode"},
    }


def inspect_wide(target: Target, inventory: dict, settings: dict) -> dict:
    uci = target.key == "uci_electricity"
    path = target.root / "raw" / "extracted" / "LD2011_2014.txt" if uci else target.primary
    archives = [target.root / row["relative_path"] for row in inventory["files"]
                if row["file_category"] == "archive"]
    if path is None or not path.is_file():
        return {
            "requirements": {"D1": item("PARTIAL" if archives else "MISSING", archives, "Expected wide input table unavailable")},
            "growth": "UNVERIFIED",
            "limitations": ["The wide data table could not be sampled."],
            "gaps": [gap("C" if archives else "A", "Readable wide observation table", "Forecasting readiness is unresolved",
                         "Inspect or extract the local archive." if archives else "Locate the original observation table.",
                         download=not archives, derivable=bool(archives))],
        }
    profile = profile_for(target, inventory, path, settings)
    columns = profile["columns"]
    small_hzmb = not uci and path.stat().st_size <= settings["max_metadata_bytes"]
    limit = (
        settings["max_records"] if settings["mode"] == "detailed" or small_hzmb
        else min(settings["max_records"], settings["sample_rows"] * 12)
    )
    stats = wide_statistics(path, columns, limit, settings["chunk_rows"], uci=uci)
    enough = len(columns) > 2 and stats["valid_cells"] > 0 and bool(stats["time_range"]) and stats["node_ids_unique"]
    d3_ok = stats["time_range"] is not None and not stats["invalid_timestamps"] and not stats["duplicate_timestamps"] and not stats["decreasing_time_steps"]
    d3_ok = d3_ok and stats["cadence"] is not None and stats["cadence"]["modal_count"] == stats["cadence"]["positive_intervals"]
    source_present = "PRESENT" if enough else "PARTIAL"
    facts = {"table": str(path), "table_profile": profile, **stats}
    if uci:
        limitations = [
            "Leading zero and first-nonzero signals are entry proxies with real-zero and clock-change ambiguity.",
            "Physical power-network adjacency has no evidence in the local release.",
        ]
        growth = "FIRST_NONZERO_PROXY"
        action = "Use no-prior graph learning and label first-nonzero or simulated growth protocols explicitly."
        gaps = [
            gap("D", "Zero semantics and installation times", "Raw zero values cannot establish real entry",
                "Preserve zeros and evaluate proxy and controlled-growth sensitivity.", priority="high"),
            gap("D", "Public electric network topology", "Physical transfer effects cannot be attributed",
                "Evaluate data-driven graph learning."),
        ]
        structural = item("NOT_APPLICABLE", [path], "No physical graph supplied; aligned histories permit inferred relationships.")
    else:
        limitations = [
            "First valid aligned reading is an observation-start proxy.",
            "Node labels support an order prior. Surveyed chainage, installation dates, datum and mechanical connections require engineering metadata.",
            "Full-record correlations can disclose future data when used as a forecasting graph.",
        ]
        growth = "FIRST_VALID_OBSERVATION_PROXY"
        action = "Use the order prior as an explicit baseline. Validate settlement units, reference datum, survey history and engineering geometry."
        gaps = [
            gap("B", "Settlement datum, units, acquisition history and installed locations", "Limits engineering interpretation",
                "Check the monitoring instrument and survey records.", priority="high"),
            gap("C", "Observation lifecycle and order-based candidates", "Window and graph readiness require causal protocol design",
                "Derive from valid readings and verified engineering identifiers.", derivable=True),
        ]
        structural = item("DERIVABLE", [path], "Monitor labels permit an order prior; physical adjacency and surveyed distances are unverified.")
        facts["candidate_element_prefix_count"] = len({
            match.group() for name in columns[1:] if (match := re.match(r"E\d+", name))
        })
    return {
        "facts": facts, "growth": growth,
        "requirements": {
            "D1": item(source_present, [path, *archives[:1]], f"{stats['rows']} rows examined with scope {stats['scope']}"),
            "D2": item(source_present, [path], f"{stats['nodes']} header node IDs; unique={stats['node_ids_unique']}"),
            "D3": item("PRESENT" if d3_ok and stats["scope"] == "full file" else "PARTIAL", [path],
                       f"Datetime and numeric validity checks over {stats['scope']}; duplicate timestamps={stats['duplicate_timestamps']}"),
            "D4": item("PARTIAL" if stats["distinct_first_valid_rows"] > 1 or uci else "UNVERIFIED", [path], limitations[0]),
            "D5": item("OPTIONAL" if uci else "PARTIAL", [path], "Client names only." if uci else "Monitoring-location labels; engineering metadata unverified."),
            "D6": structural,
        },
        "limitations": limitations, "action": action, "gaps": gaps,
        "protocols": {"inductive": "CONDITIONALLY_READY", "continuous": "CONDITIONALLY_READY",
                      "simulated_growth": "CONDITIONALLY_READY", "observed_growth_proxy": "CONDITIONALLY_READY",
                      "evidence_scope": stats["scope"]},
    }


def inspect_london(target: Target, inventory: dict, settings: dict) -> dict:
    root = target.root
    raw = root / "raw"
    partitioned = sorted(
        (raw / "partitioned_csv").glob("**/*.csv"),
        key=lambda path: (int(match.group(1)) if (match := re.search(r"_(\d+)\.csv$", path.name)) else -1, path.name),
    )
    wide_candidates = sorted(raw.glob("*.csv")) + sorted((raw / "extracted").glob("*.csv"))
    inputs = partitioned or wide_candidates[:1]
    if not inputs:
        archive = sorted(raw.glob("*.zip"))
        return {
            "requirements": {"D1": item("PARTIAL" if archive else "MISSING", archive, "No readable observation table was located")},
            "growth": "UNVERIFIED", "limitations": ["Observation files could not be sampled."],
            "gaps": [gap("C" if archive else "A", "London CSV observations", "Readiness is unresolved",
                         "Inspect the local archive." if archive else "Locate an observation release.",
                         download=not archive, derivable=bool(archive))],
        }
    profile = profile_for(target, inventory, inputs[0], settings)
    required = {"LCLid", "DateTime"}
    columns = set(profile["columns"])
    energy = next((column for column in columns if column.startswith("KWH/hh")), None)
    if not required <= columns or energy is None:
        raise ValueError("London observation table lacks household, time, or half-hour consumption columns")
    tariff = raw / "Tariffs.xlsx"
    all_columns = ["LCLid", "DateTime", energy] + (["stdorToU"] if "stdorToU" in columns else [])
    detailed = settings["mode"] == "detailed"
    per_scan = min(len(inputs), settings["london_sample_files"], settings["max_records"]) if detailed else 1
    selected = [inputs[i] for i in np.linspace(0, len(inputs) - 1, per_scan, dtype=int)]
    per_file = settings["max_records"] // len(selected) if detailed else min(settings["max_records"], settings["sample_rows"])
    stats = LongStatistics()
    truncated = False
    scanned = []
    failed = []
    for path in selected:
        rows = 0
        try:
            for block in pd.read_csv(path, dtype=str, chunksize=settings["chunk_rows"], nrows=per_file + 1,
                                     usecols=lambda column: column.strip() in all_columns):
                block.columns = block.columns.str.strip()
                if rows + len(block) > per_file:
                    truncated = True
                    block = block.iloc[:per_file - rows]
                rows += len(block)
                stats.update(block["LCLid"], block["DateTime"], block[energy], block.get("stdorToU"))
            scanned.append(str(path))
        except (ValueError, OSError, KeyError, pd.errors.ParserError) as exc:
            failed.append(f"{path}: {type(exc).__name__}: {exc}")
    full = len(scanned) == len(inputs) and not truncated and not failed
    facts = stats.summary("full selected representation" if full else "bounded prefixes across selected files")
    facts.update(table_profile=profile, representation="partitioned" if partitioned else "single-file",
                 source_files=len(inputs), alternate_single_files=len(wide_candidates) if partitioned else 0,
                 files_scanned=scanned, files_failed=failed, per_file_row_limit=per_file)
    data_status = "PRESENT" if stats.valid_rows and not failed else "PARTIAL"
    time_status = "PRESENT" if full and not stats.invalid_dates and not stats.duplicates else "PARTIAL"
    return {
        "facts": facts, "growth": "FIRST_VALID_OBSERVATION_PROXY",
        "requirements": {
            "D1": item(data_status, selected, f"{stats.valid_rows} finite observations checked in {facts['scope']}"),
            "D2": item("PRESENT" if stats.nodes else "UNVERIFIED", selected, f"{len(stats.nodes)} household IDs in the checked scope"),
            "D3": item(time_status, selected, f"Checked valid zero, missing numeric and repeated household/time rows; {stats.duplicates} repeated rows in scope."),
            "D4": item("PARTIAL", selected, "First valid record bounds are conditional on the checked partitions and prefixes."),
            "D5": item("PRESENT" if "stdorToU" in columns else "OPTIONAL",
                       [inputs[0], *([tariff] if tariff.is_file() else [])], "Tariff grouping and optional schedule workbook; household electrical topology remains unknown."),
            "D6": item("NOT_APPLICABLE", [inputs[0]], "No physical electricity graph supplied. Shared history is available for data-driven relation learning."),
        },
        "limitations": [
            "First household record is an observation-entry proxy. File prefixes can left- or right-censor histories.",
            "Half-hour records can include duplicate timestamps or ambiguous clock-change labels. Scan coverage is recorded with each result.",
            "Tariff assignment and known future tariff covariates need a documented time-of-availability protocol.",
        ],
        "warnings": failed,
        "action": "Use household IDs and preserve actual zeros. Complete a partition-level duplicate and coverage audit before selecting a continuous protocol.",
        "gaps": [
            gap("C", "Per-household availability and duplicate resolution", "Affects shared forecasting anchors",
                "Extend the scan across observed partitions and validate local-time semantics.", derivable=True),
            gap("D", "Real meter installation times and grid topology", "Limits real growth and physical interpretation",
                "Label observed growth and evaluate a no-physical-prior graph."),
        ],
        "protocols": {"inductive": "CONDITIONALLY_READY", "continuous": "CONDITIONALLY_READY",
                      "evidence_scope": facts["scope"]},
    }


def rdb_batches(paths: list[Path], limit: int, chunk_rows: int):
    remaining = limit + 1
    for path in paths:
        source = parse_usgs_rdb(path)
        while remaining > 0:
            records = list(islice(source, min(chunk_rows, remaining)))
            if not records:
                break
            remaining -= len(records)
            yield pd.DataFrame(records, columns=["site_no", "date", "discharge", "quality"])
        if remaining == 0:
            break


def inspect_usgs(target: Target, inventory: dict, settings: dict) -> dict:
    root = target.root
    upper = target.key == "upper_ohio_0503"
    huc4 = "0503" if upper else "0501"
    prefix = "upper_ohio_0503" if upper else "allegheny_0501"
    metadata = root / "station_metadata" / f"{prefix}_daily_discharge_series_inventory.csv"
    suffix = ".csv" if upper else ".rdb"
    main = sorted((root / "streamflow" / "main").glob(f"*{suffix}"))
    retired = sorted((root / "streamflow" / "retired").glob(f"*{suffix}"))
    files = main + retired
    if not files or not metadata.is_file():
        return {
            "requirements": {
                "D1": item("PARTIAL" if files else "MISSING", files[:2], "Observation or station inventory files are missing"),
                "D2": item("PARTIAL" if metadata.is_file() else "MISSING", [metadata] if metadata.is_file() else [], "Station inventory"),
            },
            "growth": "UNVERIFIED", "limitations": ["Flow-to-station mapping could not be evaluated."],
            "gaps": [gap("A", "Flow files or station inventory", "Cannot establish node observations",
                         "Locate the matching basin acquisition.", priority="high", download=True)],
        }
    station = pd.read_csv(metadata, dtype=str)
    require_station_huc(station, huc4)
    station_ids = set(station["site_no"].dropna())
    coords = station[["longitude", "latitude"]].apply(pd.to_numeric, errors="coerce")
    coordinate_rows = int((coords["latitude"].between(-90, 90) & coords["longitude"].between(-180, 180)).sum())
    duplicate_series = int(station["series_id"].duplicated().sum())
    candidates = [root / p for p in inventory["profiles"] if p.lower().endswith(".gdb")]
    gdb = next((path for path in candidates if f"_{huc4}_" in path.name), None)
    topology = inventory["profiles"].get(gdb.relative_to(root).as_posix(), {}) if gdb else {}
    flow_fields = next((layer.get("fields", []) for layer in topology.get("layers", [])
                       if layer["name"] == "NHDPlusFlow"), [])
    ids_lower = {name.lower() for name in flow_fields}
    direction_verified = {"fromnhdpid", "tonhdpid", "direction"} <= ids_lower
    gdb_metadata = root / "hydrography" / f"NHDPLUS_H_{huc4}_HU4_GDB.xml"
    xml_matches = (
        gdb_metadata.is_file() and gdb_metadata.stat().st_size <= settings["max_metadata_bytes"]
        and huc4 in gdb_metadata.read_text(encoding="utf-8", errors="replace")
    )
    wbd_codes = topology.get("wbd_huc4_values")
    basin_verified = xml_matches and (wbd_codes is None or huc4 in wbd_codes)
    detailed = settings["mode"] == "detailed"
    cap = settings["max_records"]
    data_profile = profile_for(target, inventory, (main or retired)[0], settings)
    fields = data_profile["columns"]
    rdb_code = any("00060_00003" in field for field in fields)
    stats = LongStatistics()
    manifest_path = root / "provenance" / "streamflow_1990-01-01_2025-12-31_summary.json"
    manifest_rows = None
    manifest = None
    if upper and manifest_path.is_file():
        manifest = read_json(manifest_path, settings["max_metadata_bytes"])
        manifest_rows = int(manifest["observation_rows"])
        if manifest["huc4"] != huc4 or manifest["main_window"] != [str(GRID_START.date()), str(GRID_END.date())]:
            raise ValueError("Unexpected HUC4 or date range in discharge inventory")
    series_match = "UNVERIFIED"
    if upper:
        passed = True
        lookup = station.drop_duplicates("series_id").set_index("series_id")["site_id"]
        sample_files = files if detailed else [*main[:1], *retired[:1]]
        complete = detailed and manifest_rows is not None and manifest_rows <= cap
        expected = {}
        if complete:
            observed_files = {path.relative_to(root / "streamflow").as_posix(): path for path in files}
            expected = {entry["file"]: int(entry["rows"]) for entry in manifest["streamflow_files"]}
            if (
                not expected.keys() <= observed_files.keys() or len(expected) != len(manifest["streamflow_files"])
                or sum(expected.values()) != manifest_rows
            ):
                raise ValueError("Invalid or missing 0503 acquisition manifest batch entries")
            sample_files = [observed_files[name] for name in expected]
        for path in sample_files:
            limit = min(cap - stats.rows, settings["sample_rows"]) if not detailed else cap - stats.rows
            if limit <= 0 and not complete:
                break
            relative = path.relative_to(root / "streamflow").as_posix()
            before = stats.rows
            if complete:
                limit = expected[relative] + 1
            for block in pd.read_csv(path, dtype=str, chunksize=settings["chunk_rows"], nrows=limit):
                dates = pd.to_datetime(block["time"], format="%Y-%m-%d", errors="coerce")
                date_ok = dates.between(GRID_START, GRID_END) if path.parent.name == "main" else dates.lt(GRID_START)
                passed &= bool(
                    block["time_series_id"].map(lookup).eq(block["monitoring_location_id"]).all()
                    and block["parameter_code"].eq("00060").all()
                    and block["statistic_id"].eq("00003").all()
                    and block["unit_of_measure"].eq("ft^3/s").all()
                    and date_ok.all()
                )
                stats.update(block["monitoring_location_id"].str.removeprefix("USGS-"), dates,
                             block["value"], block["approval_status"])
            if complete and stats.rows - before != expected[relative]:
                raise ValueError(f"Observation count disagrees with the 0503 acquisition manifest in {relative}")
        series_match = ("MATCH" if complete else "MATCH_IN_SAMPLE") if passed and stats.rows else "MISMATCH"
        scope = "full manifest-listed daily files" if complete else "bounded sample of daily files"
    elif detailed:
        truncated = False
        for block in rdb_batches(files, cap, settings["chunk_rows"]):
            if stats.rows + len(block) > cap:
                truncated = True
                block = block.iloc[:cap - stats.rows]
            stats.update(block["site_no"], block["date"], block["discharge"], block["quality"])
        scope = "bounded RDB scan" if truncated else "full RDB files"
    else:
        for path in [*main[:1], *retired[:1]]:
            records = list(islice(parse_usgs_rdb(path), min(settings["sample_rows"], cap - stats.rows)))
            block = pd.DataFrame(records, columns=["site_no", "date", "discharge", "quality"])
            stats.update(block["site_no"], block["date"], block["discharge"], block["quality"])
        scope = "bounded sample of RDB files"
    unknown = sorted(stats.nodes - station_ids)
    detail = stats.summary(scope)
    cutoff = pd.Timestamp("1990-01-01")
    historical = {key for key, value in stats.first.items() if value < cutoff}
    main_observed = {key for key, value in stats.last.items() if value >= cutoff}
    detail.update(
        huc4=huc4, station_inventory_rows=len(station), inventory_stations=len(station_ids),
        coordinate_rows=coordinate_rows, duplicate_series_ids=duplicate_series,
        station_ids_missing_from_inventory=unknown, series_id_join=series_match,
        main_files=len(main), retired_files=len(retired), acquisition_manifest_rows=manifest_rows,
        daily_mean_parameter_confirmed=series_match in {"MATCH_IN_SAMPLE", "MATCH"} if upper else rdb_code,
        observation_fields=fields, station_and_series_fields=list(station.columns),
        filegdb=str(gdb) if gdb else None, gdb_product_xml_matches=xml_matches, wbd_huc4_values=wbd_codes,
        nhdplus_hr_connectivity_fields=flow_fields, hr_direction_fields_verified=direction_verified,
        gis_status=topology.get("status", "MISSING"), gdb_catalog_hints=topology.get("catalog_hints", []),
        dated_archive_starts=int(station["begin"].notna().sum()),
        stations_with_valid_pre_1990_rows=len(historical),
        stations_with_valid_main_window_rows=len(main_observed),
        stations_with_valid_rows_in_both_windows=len(historical & main_observed),
    )
    good = stats.valid_rows > 0 and not unknown and series_match != "MISMATCH"
    crosswalk_evidence = [gdb, metadata] if gdb else [metadata]
    limitations = [
        "First valid observation and time-series metadata begin are archive proxies. Commissioning dates remain unverified.",
        "Retired-station files and main-window files represent distinct observation coverage.",
        "Physical graph use requires a verified station-to-HR-reach crosswalk and boundary connectivity review. HR identifiers must remain version-matched.",
        "The NWIS RDB headers encode parameter/statistic and qualifier columns. Modern series IDs join separately."
        if not upper else "OGC approval flags are available. Provisional records need an explicit availability policy.",
    ]
    gaps = [
        gap("C", "Station-to-HR reach mapping and directed station edges", "Reach adjacency cannot be used directly as station adjacency",
            "Match coordinates and trace physically connected reaches within the verified basin.", priority="high", derivable=True),
        gap("D", "Archive entry versus deployment date", "Limits true lifecycle claims",
            "Report observed-entry cohorts and characterize censoring."),
    ]
    if topology.get("status") == "DEPENDENCY_MISSING":
        gaps.append(gap("E", "FileGDB layer schema and CRS", "Network content could not be confirmed with the current interpreter",
                        "Use the existing GIS-capable environment for layer inspection."))
    return {
        "facts": detail, "growth": "FIRST_VALID_ARCHIVE_PROXY",
        "requirements": {
            "D1": item("PRESENT" if good else "PARTIAL", files[:1], f"{stats.valid_rows} finite daily observations checked"),
            "D2": item("PRESENT" if good else "PARTIAL", [metadata, *files[:1]],
                       f"{len(station_ids)} inventory IDs, {len(unknown)} IDs unjoined in {scope}"),
            "D3": item("PRESENT" if good and scope.startswith("full") and stats.duplicates == 0 else "PARTIAL", files[:1],
                       f"Daily dates and validity audited in {scope}; repeated station/days={stats.duplicates}"),
            "D4": item("PARTIAL", [metadata, *retired[:1]], "Archive begin/end and observed history support lifecycle proxies."),
            "D5": item("PRESENT" if coordinate_rows else "PARTIAL", [metadata],
                       f"{coordinate_rows} inventory rows with plausible lon/lat; CRS confirmation is separate."),
            "D6": item("DERIVABLE" if direction_verified and basin_verified else
                       "PARTIAL" if topology.get("status") == "PRESENT" else topology.get("status", "MISSING"),
                       crosswalk_evidence, "Matching HUC4 HR product. Station reach mapping requires a subsequent audit."),
        },
        "limitations": limitations, "gaps": gaps,
        "action": "Screen station histories and shared forecast availability; verify HR reach mapping before a physical graph experiment.",
        "protocols": {"inductive": "CONDITIONALLY_READY", "continuous": "CONDITIONALLY_READY",
                      "evidence_scope": scope},
    }


def inspect_dataset(target: Target, inventory: dict, settings: dict) -> dict:
    if target.key == "evoxxltraffic":
        return inspect_evo(target, inventory, settings)
    if target.key in USGS_SUBSETS:
        return inspect_usgs(target, inventory, settings)
    if target.key == "london_smart_meters":
        return inspect_london(target, inventory, settings)
    return inspect_wide(target, inventory, settings)
