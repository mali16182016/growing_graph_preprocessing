from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inspect_raw_data import scan_gdb_catalog
from preprocess_usgs_nhdplus import read_rdb_files
from .usgs_observations import GRID_END, GRID_START, read_upper_ohio, require_station_huc, select_usgs_sites
from .usgs_raw_paths import allegheny_raw_inputs
from .utils import DEFAULT_DATASETS_ROOT, PROJECT_ROOT, assign_arrival_groups, load_config


def audit_basin(
    huc4: str, name: str, root: Path, observations: pd.DataFrame, inventory: pd.DataFrame,
    file_count: int, cfg: dict, ratios: list[float],
) -> dict:
    require_station_huc(inventory, huc4)
    site_ids = set(observations["site_no"])
    inventory_ids = set(inventory["site_no"])
    if not site_ids <= inventory_ids:
        raise ValueError(f"{huc4} observations reference stations outside the basin inventory")
    main, eligible, splits = select_usgs_sites(observations, cfg, ratios)
    arrivals = eligible["arrival_idx"].to_numpy(dtype=np.int64)
    counts = None
    if np.unique(arrivals).size >= 3:
        groups = assign_arrival_groups(arrivals)
        counts = {label: int((groups == label).sum()) for label in ("early", "mid", "late")}
    minimum_nodes = int(cfg["minimum_nodes"])
    gdb = root / "hydrography" / "extracted" / f"NHDPLUS_H_{huc4}_HU4_GDB.gdb"
    layers = scan_gdb_catalog(gdb)
    historical_sites = set(observations.loc[observations["date"].lt(GRID_START), "site_no"])
    return {
        "huc4": huc4,
        "basin_name": name,
        "raw_directory": str(root),
        "observation_files": file_count,
        "observed_stations": len(site_ids),
        "inventory_stations": len(inventory_ids),
        "observations_at_screening_input": len(observations),
        "approval_status_counts": (
            observations["approval_status"].fillna("missing").value_counts().to_dict()
            if "approval_status" in observations else None
        ),
        "main_window": [str(GRID_START.date()), str(GRID_END.date())],
        "main_window_stations": int(main["site_no"].nunique()),
        "main_window_nonfinite_rows": int((~np.isfinite(main["discharge"].to_numpy(dtype=np.float32))).sum()),
        "historical_stations": len(historical_sites),
        "stations_in_both_windows": len(historical_sites & set(main["site_no"])),
        "lookback": int(cfg["lookback"]),
        "horizon": int(cfg["horizon"]),
        "splits": splits,
        "minimum_test_coverage": float(cfg["minimum_test_coverage"]),
        "eligible_stations": len(eligible),
        "minimum_eligible_stations": minimum_nodes,
        "meets_station_count_requirement": len(eligible) >= minimum_nodes,
        "eligible_left_boundary_arrivals": int((arrivals == 0).sum()),
        "arrival_group_counts": counts,
        "meets_primary_arrival_group_minimum": counts is not None and min(counts.values()) >= 15,
        "topology": {
            "filegdb": str(gdb),
            "catalog_names": layers,
            "network_tables_present": {"NHDFlowline", "NHDPlusFlow"} <= set(layers),
        },
    }


def markdown(results: list[dict]) -> str:
    first = results[0]
    lines = [
        "# USGS basin eligibility audit", "",
        f"Daily modeling window {first['main_window'][0]} to {first['main_window'][1]}. "
        f"The common screen requires {first['lookback']} valid training and pre-test days, "
        f"at least {first['minimum_test_coverage']:.0%} test coverage, nonconstant training data, "
        "and observations through the final month.", "",
        "| Basin | Files | Inventory stations | Observed stations | Eligible | Arrivals at grid start | Early / mid / late | Station minimum met |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for result in results:
        counts = result["arrival_group_counts"]
        groups = " / ".join(str(counts[label]) for label in ("early", "mid", "late")) if counts else "Unavailable"
        outcome = "Yes" if result["meets_station_count_requirement"] else "No"
        lines.append(
            f"| {result['basin_name']} {result['huc4']} | {result['observation_files']} | "
            f"{result['inventory_stations']} | {result['observed_stations']} | "
            f"{result['eligible_stations']} | {result['eligible_left_boundary_arrivals']} | "
            f"{groups} | {outcome} |"
        )
    lines.extend(("", f"Minimum eligible stations **{first['minimum_eligible_stations']}**. "
                  "Primary arrival-cohort inference requires at least 15 stations in each true cohort.", ""))
    for result in results:
        if not result["meets_primary_arrival_group_minimum"]:
            lines.append(f"- {result['basin_name']} {result['huc4']} falls below the true-cohort minimum.")
        if result["topology"]["network_tables_present"]:
            lines.append(
                f"- The {result['huc4']} FileGDB catalog contains NHDFlowline and NHDPlusFlow. "
                "A station-level graph requires a station-to-flowline crosswalk."
            )
    lines.extend((
        "", "The `usgs_nhdplus` benchmark uses Allegheny 0501 and a spatial HUC8 prior. "
        "Upper Ohio 0503 is assessed at raw-data screening stage.",
        "", "[USGS NHDPlus HR user guide](https://pubs.usgs.gov/publication/sir20255031)", "",
    ))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit local Allegheny and Upper Ohio acquisitions.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, ratios = config["usgs_nhdplus"], config["common"]["split_ratios"]
    root = args.datasets_root.resolve() / "usgs_nhdplus"
    allegheny, paths, inventory_path = allegheny_raw_inputs(root)
    observations = read_rdb_files(paths)
    inventory = pd.read_csv(inventory_path, dtype=str)
    results = [audit_basin("0501", "Allegheny", allegheny, observations, inventory, len(paths), cfg, ratios)]

    upper_ohio = root / "upper_ohio_0503"
    observations, inventory, count = read_upper_ohio(upper_ohio)
    results.append(audit_basin("0503", "Upper Ohio", upper_ohio, observations, inventory, count, cfg, ratios))

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = args.report_dir / "usgs_basin_audit.md"
    report.write_text(markdown(results), encoding="utf-8")
    report.with_suffix(".json").write_text(
        json.dumps({"basins": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    for result in results:
        print(f"HUC4 {result['huc4']}: {result['eligible_stations']}/{result['minimum_eligible_stations']} eligible stations")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
