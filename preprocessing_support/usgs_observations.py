from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import chronological_splits


GRID_START = pd.Timestamp("1990-01-01")
GRID_END = pd.Timestamp("2025-12-31")


def require_station_huc(inventory: pd.DataFrame, huc4: str) -> None:
    if inventory.empty or not inventory["huc12"].str.fullmatch(rf"{huc4}(?:\d{{4}}|\d{{8}})", na=False).all():
        raise ValueError(f"Expected a nonempty USGS inventory of HUC8/HUC12 codes within HUC4 {huc4}")


def read_upper_ohio(root: Path, *, include_qualifier: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read the verified HUC4 0503 acquisition and check its join keys."""
    inventory = pd.read_csv(
        root / "station_metadata" / "upper_ohio_0503_daily_discharge_series_inventory.csv",
        dtype=str,
    )
    require_station_huc(inventory, "0503")
    if inventory[["series_id", "site_id", "site_no"]].isna().any().any() or inventory["series_id"].duplicated().any():
        raise ValueError("Invalid Upper Ohio time-series inventory keys")
    if not inventory["site_id"].eq("USGS-" + inventory["site_no"]).all():
        raise ValueError("Upper Ohio inventory station identifiers disagree")
    site_by_series = inventory.set_index("series_id")["site_id"]
    manifest_path = root / "provenance" / "streamflow_1990-01-01_2025-12-31_summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["huc4"] != "0503" or manifest["main_window"] != [str(GRID_START.date()), str(GRID_END.date())]:
        raise ValueError("Unexpected HUC4 or date window in the Upper Ohio acquisition summary")

    columns = [
        "time_series_id", "monitoring_location_id", "parameter_code", "statistic_id",
        "time", "value", "unit_of_measure", "approval_status",
    ]
    if include_qualifier:
        columns.append("qualifier")
    paths: set[Path] = set()
    batches = []
    for entry in manifest["streamflow_files"]:
        relative = Path(entry["file"])
        if (
            len(relative.parts) != 2 or relative.parts[0] not in {"main", "retired"}
            or not relative.name.startswith(f"upper_ohio_0503_{relative.parts[0]}_")
            or relative.suffix != ".csv" or relative in paths
        ):
            raise ValueError(f"Invalid or duplicate Upper Ohio batch path: {relative}")
        paths.add(relative)
        batch = pd.read_csv(root / "streamflow" / relative, usecols=columns, dtype=str)
        if (
            len(batch) != int(entry["rows"]) or not batch["parameter_code"].eq("00060").all()
            or not batch["statistic_id"].eq("00003").all()
            or not batch["unit_of_measure"].eq("ft^3/s").all()
            or not batch["time_series_id"].map(site_by_series).eq(batch["monitoring_location_id"]).all()
        ):
            raise ValueError(f"Upper Ohio row count, series, parameter, or units mismatch in {relative}")
        dates = pd.to_datetime(batch["time"], format="%Y-%m-%d", errors="raise")
        in_window = dates.between(GRID_START, GRID_END)
        if dates.isna().any() or (relative.parts[0] == "main" and not in_window.all()):
            raise ValueError(f"Invalid main-window dates in {relative}")
        if relative.parts[0] == "retired" and not dates.lt(GRID_START).all():
            raise ValueError(f"Retired observations overlap the main window in {relative}")
        standardized = pd.DataFrame({
            "site_no": batch["monitoring_location_id"].str.removeprefix("USGS-"),
            "date": dates,
            "discharge": pd.to_numeric(batch["value"], errors="coerce"),
            "approval_status": batch["approval_status"],
        })
        if include_qualifier:
            standardized["qualifier"] = batch["qualifier"].fillna("")
        batches.append(standardized)
    if not batches:
        raise ValueError("Upper Ohio acquisition has no daily observation batches")
    observations = pd.concat(batches, ignore_index=True)
    if len(observations) != int(manifest["observation_rows"]):
        raise ValueError("Upper Ohio total row count disagrees with the acquisition summary")
    if observations.duplicated(["site_no", "date"]).any():
        raise ValueError("Duplicate site/day in Upper Ohio; resolve competing observations before screening")
    return observations, inventory, len(paths)


def select_usgs_sites(
    observations: pd.DataFrame, cfg: dict, split_ratios: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Apply the same daily eligibility rules to either basin."""
    dates = pd.date_range(GRID_START, GRID_END, freq="D")
    lookback, horizon = int(cfg["lookback"]), int(cfg["horizon"])
    splits = chronological_splits(len(dates), np.array([0]), lookback, horizon, split_ratios)
    train_end, test_start = splits["train_end"], splits["test_start"]
    main = observations.loc[observations["date"].between(GRID_START, GRID_END)].copy()
    valid = main[np.isfinite(main["discharge"].to_numpy(dtype=np.float32))]
    stats = valid.groupby("site_no").agg(first=("date", "min"), last=("date", "max"))
    stats["arrival_idx"] = (stats["first"] - GRID_START).dt.days

    train = valid[valid["date"] < dates[train_end]].groupby("site_no")["discharge"]
    stats["train_valid"] = train.size().reindex(stats.index, fill_value=0)
    stats["train_std"] = train.std().reindex(stats.index, fill_value=0.0)
    pretest = valid[valid["date"] < dates[test_start]].groupby("site_no").size()
    stats["pretest_valid"] = pretest.reindex(stats.index, fill_value=0)
    test = valid[valid["date"] >= dates[test_start]].groupby("site_no").size()
    stats["test_coverage"] = test.reindex(stats.index, fill_value=0) / (len(dates) - test_start)

    eligible = stats[
        (stats["arrival_idx"] < train_end)
        & (stats["arrival_idx"] + lookback + horizon <= test_start)
        & (stats["train_valid"] >= lookback)
        & (stats["pretest_valid"] >= lookback)
        & (stats["test_coverage"] >= float(cfg["minimum_test_coverage"]))
        & (stats["last"] >= GRID_END - pd.Timedelta(days=31))
        & (stats["train_std"] > 1e-8)
    ]
    return main, eligible, splits
