from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from preprocessing_support.usgs_observations import require_station_huc
from preprocessing_support.usgs_raw_paths import allegheny_raw_inputs

DEFAULT_DATASETS_ROOT = Path(r"E:\Projects_Python\immersed_tunnel\datasets")
PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return value


def bounded_tree(root: Path, max_depth: int = 3, max_entries: int = 120) -> list[str]:
    rows: list[str] = []
    if not root.exists():
        return ["[missing directory]"]
    for path in sorted(root.rglob("*"), key=lambda p: str(p).lower()):
        relative = path.relative_to(root)
        if len(relative.parts) > max_depth:
            continue
        if any(part in {".cache", "incomplete"} for part in relative.parts):
            continue
        suffix = "/" if path.is_dir() else f" ({path.stat().st_size} bytes)"
        rows.append(f"{'  ' * (len(relative.parts) - 1)}{relative.name}{suffix}")
        if len(rows) >= max_entries:
            rows.append(f"... truncated after {max_entries} entries")
            break
    return rows


def file_inventory(root: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    bytes_by_extension: Counter[str] = Counter()
    file_count = 0
    total_bytes = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        file_count += 1
        size = path.stat().st_size
        total_bytes += size
        ext = path.suffix.lower() or "[no extension]"
        counts[ext] += 1
        bytes_by_extension[ext] += size
    return {
        "file_count": file_count,
        "total_bytes": total_bytes,
        "extensions": {
            ext: {"count": counts[ext], "bytes": bytes_by_extension[ext]}
            for ext in sorted(counts, key=lambda x: (-counts[x], x))
        },
    }


def iso_end(start: str, slots: int, interval_minutes: int) -> str:
    dt = datetime.fromisoformat(start) + timedelta(minutes=(slots - 1) * interval_minutes)
    return dt.isoformat()


def array_description(array: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }
    if np.issubdtype(array.dtype, np.number) and array.size:
        finite = np.isfinite(array)
        result.update(
            {
                "nan_or_inf_count": int(array.size - finite.sum()),
                "zero_fraction": float(np.mean(array[finite] == 0)) if finite.any() else None,
                "min": float(array[finite].min()) if finite.any() else None,
                "max": float(array[finite].max()) if finite.any() else None,
            }
        )
    elif array.dtype == np.bool_:
        result["true_fraction"] = float(array.mean()) if array.size else None
    return result


def inspect_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: array_description(archive[key]) for key in archive.files}


def inspect_evo(root: Path) -> dict[str, Any]:
    log("Inspecting EvoXXLTraffic catalogs and representative NPZ files")
    full_catalog_path = root / "full_year" / "catalog.json"
    tfnsw_catalog_path = root / "tfnsw" / "catalog.json"
    full_catalog = json.loads(full_catalog_path.read_text(encoding="utf-8"))
    tfnsw_catalog = json.loads(tfnsw_catalog_path.read_text(encoding="utf-8"))
    entries = full_catalog["entries"]
    tf_entries = tfnsw_catalog["entries"]

    district_summary: dict[str, Any] = {}
    arrival_year_counts: Counter[int] = Counter()
    for district in sorted({entry["district"] for entry in entries}):
        district_entries = sorted(
            (entry for entry in entries if entry["district"] == district),
            key=lambda item: item["year"],
        )
        first_seen: dict[int, int] = {}
        for entry in district_entries:
            for sensor_id in entry["sensor_ids"]:
                first_seen.setdefault(int(sensor_id), int(entry["year"]))
        local_counts = Counter(first_seen.values())
        arrival_year_counts.update(local_counts)
        district_summary[district] = {
            "years": [int(district_entries[0]["year"]), int(district_entries[-1]["year"])],
            "year_count": len(district_entries),
            "interval_minutes": sorted({int(e["interval_minutes"]) for e in district_entries}),
            "sensor_count_min": min(int(e["sensors"]) for e in district_entries),
            "sensor_count_max": max(int(e["sensors"]) for e in district_entries),
            "unique_sensor_ids": len(first_seen),
            "first_seen_year_counts": dict(sorted(local_counts.items())),
        }

    full_starts = [entry["start"] for entry in entries]
    full_ends = [
        iso_end(entry["start"], int(entry["slots"]), int(entry["interval_minutes"]))
        for entry in entries
    ]
    tf_ends = [
        iso_end(entry["start"], int(entry["slots"]), int(entry["interval_minutes"]))
        for entry in tf_entries
    ]

    sample_paths = [
        root / entries[0]["file"].replace("/", "\\"),
        root / entries[0]["graph"].replace("/", "\\"),
        root / "caches" / "pems03" / "2001" / "data.npz",
        root / "caches" / "pems03" / "2001" / "graph.npz",
        root / tf_entries[0]["file"].replace("/", "\\"),
        root / tf_entries[0]["graph"].replace("/", "\\"),
    ]
    npz_samples = {
        str(path.relative_to(root)): inspect_npz(path)
        for path in sample_paths
        if path.exists()
    }

    coordinate_files = sorted((root / "coordinates").glob("coordinates_*.csv.gz"))
    coordinate_sample: list[dict[str, str]] = []
    coordinate_columns: list[str] = []
    if coordinate_files:
        with gzip.open(coordinate_files[0], "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            coordinate_columns = reader.fieldnames or []
            coordinate_sample = [row for _, row in zip(range(3), reader)]

    cache_sample = npz_samples.get("caches\\pems03\\2001\\data.npz", {})
    mask_rates = {
        key: cache_sample[key].get("true_fraction")
        for key in ["observed", "available", "record_present", "flow_reported"]
        if key in cache_sample
    }

    return {
        "path": str(root),
        "inventory": file_inventory(root),
        "tree": bounded_tree(root),
        "catalog_description": full_catalog.get("description"),
        "full_year": {
            "entries": len(entries),
            "districts": district_summary,
            "time_start": min(full_starts),
            "time_end": max(full_ends),
            "interval_minutes": sorted({int(e["interval_minutes"]) for e in entries}),
            "sensor_count_per_entry": {
                "min": min(int(e["sensors"]) for e in entries),
                "median": float(np.median([int(e["sensors"]) for e in entries])),
                "max": max(int(e["sensors"]) for e in entries),
            },
            "first_seen_year_counts_all_districts": dict(sorted(arrival_year_counts.items())),
            "missingness_note": (
                "full_year/x is stored and filled and therefore has no NaN-based missingness; "
                "observation availability must be recovered from cache mask arrays or source metadata"
            ),
        },
        "tfnsw": {
            "entries": len(tf_entries),
            "time_start": min(e["start"] for e in tf_entries),
            "time_end": max(tf_ends),
            "interval_minutes": sorted({int(e["interval_minutes"]) for e in tf_entries}),
            "nodes_min": min(int(e["sensors"]) for e in tf_entries),
            "nodes_max": max(int(e["sensors"]) for e in tf_entries),
            "note": "Supplementary hourly dataset; catalog states it is not part of the corrected benchmark.",
        },
        "npz_samples": npz_samples,
        "cache_mask_true_fractions_sample_pems03_2001": mask_rates,
        "coordinate_files": len(coordinate_files),
        "coordinate_columns": coordinate_columns,
        "coordinate_sample": coordinate_sample,
        "topology_available": True,
        "topology_note": "Year-specific dense adjacency arrays are stored as graph NPZ files.",
    }


def numeric_suffix(path: Path) -> int:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else sys.maxsize


def merge_min(target: dict[str, str], values: pd.Series) -> None:
    for key, value in values.items():
        text = str(value)
        if key not in target or text < target[key]:
            target[str(key)] = text


def add_counts(target: Counter[str], values: pd.Series) -> None:
    for key, value in values.items():
        target[str(key)] += int(value)


def inspect_london(root: Path, mode: str) -> dict[str, Any]:
    csv_dir = root / "raw" / "partitioned_csv" / "Small LCL Data"
    files = sorted(csv_dir.glob("*.csv"), key=numeric_suffix)
    selected = files if mode == "full" else files[:3]
    log(f"Inspecting London Smart Meters ({mode} scan: {len(selected)}/{len(files)} CSV files)")

    total_rows = 0
    missing_kwh = 0
    invalid_timestamps = 0
    timestamp_min: str | None = None
    timestamp_max: str | None = None
    arrivals: dict[str, str] = {}
    valid_by_household: Counter[str] = Counter()
    missing_by_household: Counter[str] = Counter()
    tariff_counts: Counter[str] = Counter()
    columns: list[str] = []
    sample_rows: list[dict[str, Any]] = []
    start_time = time.time()

    for file_index, path in enumerate(selected, start=1):
        for frame in pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            chunksize=250_000,
            low_memory=False,
        ):
            frame.columns = [str(column).strip() for column in frame.columns]
            if not columns:
                columns = list(frame.columns)
                sample_rows = frame.head(3).to_dict(orient="records")
            id_col = "LCLid"
            tariff_col = "stdorToU"
            time_col = "DateTime"
            value_col = next(column for column in frame.columns if column.startswith("KWH/hh"))
            ids = frame[id_col].astype(str).str.strip()
            timestamps = frame[time_col].astype(str).str.strip()
            raw_values = frame[value_col].astype(str).str.strip()
            values = pd.to_numeric(raw_values.str.replace(",", ".", regex=False), errors="coerce")
            valid = values.notna() & timestamps.ne("") & ids.ne("")
            invalid_time = timestamps.eq("")

            total_rows += len(frame)
            missing_kwh += int(values.isna().sum())
            invalid_timestamps += int(invalid_time.sum())
            if timestamps.ne("").any():
                local_min = timestamps[timestamps.ne("")].min()
                local_max = timestamps[timestamps.ne("")].max()
                timestamp_min = local_min if timestamp_min is None else min(timestamp_min, local_min)
                timestamp_max = local_max if timestamp_max is None else max(timestamp_max, local_max)
            if valid.any():
                merge_min(arrivals, frame.loc[valid].assign(_id=ids[valid], _ts=timestamps[valid]).groupby("_id")["_ts"].min())
                add_counts(valid_by_household, ids[valid].value_counts())
            if (~valid).any():
                add_counts(missing_by_household, ids[~valid & ids.ne("")].value_counts())
            add_counts(tariff_counts, frame[tariff_col].astype(str).str.strip().value_counts())

        if file_index == 1 or file_index % 10 == 0 or file_index == len(selected):
            log(
                f"London progress {file_index}/{len(selected)} files; "
                f"rows={total_rows:,}, households={len(arrivals):,}"
            )

    arrival_values = sorted(arrivals.values())
    elapsed = time.time() - start_time

    tariff_path = root / "raw" / "Tariffs.xlsx"
    tariff_workbook: dict[str, Any] = {}
    if tariff_path.exists():
        import openpyxl

        workbook = openpyxl.load_workbook(tariff_path, read_only=True, data_only=True)
        tariff_workbook = {
            "sheet_names": workbook.sheetnames,
            "sheets": {
                ws.title: {
                    "rows": ws.max_row,
                    "columns": ws.max_column,
                    "sample": [list(row) for row in ws.iter_rows(min_row=1, max_row=min(5, ws.max_row), values_only=True)],
                }
                for ws in workbook.worksheets
            },
        }

    return {
        "path": str(root),
        "inventory": file_inventory(root),
        "tree": bounded_tree(root),
        "scan_mode": mode,
        "csv_files_total": len(files),
        "csv_files_scanned": len(selected),
        "columns": columns,
        "sample_rows": sample_rows,
        "rows_scanned": total_rows,
        "households_with_valid_observations": len(arrivals),
        "time_start": timestamp_min,
        "time_end": timestamp_max,
        "nominal_frequency": "30 minutes",
        "missing_or_non_numeric_kwh": missing_kwh,
        "missing_or_non_numeric_kwh_fraction": missing_kwh / total_rows if total_rows else None,
        "invalid_or_blank_timestamp_count": invalid_timestamps,
        "tariff_group_row_counts": dict(tariff_counts),
        "arrival_time_quantiles": {
            "min": arrival_values[0] if arrival_values else None,
            "q25": arrival_values[int(0.25 * (len(arrival_values) - 1))] if arrival_values else None,
            "median": arrival_values[int(0.50 * (len(arrival_values) - 1))] if arrival_values else None,
            "q75": arrival_values[int(0.75 * (len(arrival_values) - 1))] if arrival_values else None,
            "max": arrival_values[-1] if arrival_values else None,
        },
        "valid_rows_per_household": {
            "min": min(valid_by_household.values()) if valid_by_household else None,
            "median": float(np.median(list(valid_by_household.values()))) if valid_by_household else None,
            "max": max(valid_by_household.values()) if valid_by_household else None,
        },
        "households_with_any_missing_kwh": sum(1 for count in missing_by_household.values() if count > 0),
        "tariffs_workbook": tariff_workbook,
        "scan_seconds": elapsed,
        "topology_available": True,
        "topology_note": (
            "No physical topology. stdorToU and the half-hourly Tariffs workbook provide tariff attributes; "
            "ACORN metadata is not present in the downloaded files."
        ),
    }


def inspect_uci(root: Path) -> dict[str, Any]:
    path = root / "raw" / "extracted" / "LD2011_2014.txt"
    log("Inspecting the complete UCI electricity text file in chunks")
    first_nonzero: np.ndarray | None = None
    valid_counts: np.ndarray | None = None
    zero_counts: np.ndarray | None = None
    missing_counts: np.ndarray | None = None
    row_offset = 0
    first_timestamp: str | None = None
    last_timestamp: str | None = None
    columns: list[str] = []
    sample_rows: list[dict[str, Any]] = []

    for chunk_index, frame in enumerate(
        pd.read_csv(path, sep=";", decimal=",", chunksize=4096, index_col=0),
        start=1,
    ):
        if not columns:
            columns = [str(column) for column in frame.columns]
            sample_rows = frame.head(3).reset_index().to_dict(orient="records")
            first_nonzero = np.full(len(columns), -1, dtype=np.int64)
            valid_counts = np.zeros(len(columns), dtype=np.int64)
            zero_counts = np.zeros(len(columns), dtype=np.int64)
            missing_counts = np.zeros(len(columns), dtype=np.int64)
            first_timestamp = str(frame.index[0])
        last_timestamp = str(frame.index[-1])
        values = frame.to_numpy(dtype=np.float64, copy=False)
        finite = np.isfinite(values)
        nonzero = finite & (values != 0)
        valid_counts += finite.sum(axis=0)
        zero_counts += (finite & (values == 0)).sum(axis=0)
        missing_counts += (~finite).sum(axis=0)
        unresolved = first_nonzero < 0
        columns_with_nonzero = nonzero.any(axis=0) & unresolved
        if columns_with_nonzero.any():
            first_positions = np.argmax(nonzero[:, columns_with_nonzero], axis=0)
            first_nonzero[columns_with_nonzero] = row_offset + first_positions
        row_offset += len(frame)
        if chunk_index % 10 == 0:
            log(f"UCI progress: {row_offset:,} rows")

    assert first_nonzero is not None
    assert valid_counts is not None
    assert zero_counts is not None
    assert missing_counts is not None
    arrived = first_nonzero[first_nonzero >= 0]
    return {
        "path": str(root),
        "inventory": file_inventory(root),
        "tree": bounded_tree(root),
        "data_file": str(path),
        "file_bytes": path.stat().st_size,
        "rows": row_offset,
        "client_columns": len(columns),
        "columns_sample": columns[:10],
        "sample_rows": sample_rows,
        "time_start": first_timestamp,
        "time_end": last_timestamp,
        "nominal_frequency": "15 minutes",
        "missing_value_count": int(missing_counts.sum()),
        "zero_value_fraction": float(zero_counts.sum() / valid_counts.sum()),
        "all_zero_clients": int(np.sum(first_nonzero < 0)),
        "first_nonzero_arrival_idx": {
            "min": int(arrived.min()) if arrived.size else None,
            "q25": int(np.quantile(arrived, 0.25)) if arrived.size else None,
            "median": int(np.quantile(arrived, 0.50)) if arrived.size else None,
            "q75": int(np.quantile(arrived, 0.75)) if arrived.size else None,
            "max": int(arrived.max()) if arrived.size else None,
            "distinct_count": int(np.unique(arrived).size),
        },
        "topology_available": False,
        "topology_note": "No physical, spatial, or attribute topology is included; prior_adj should be absent/None.",
    }


def parse_usgs_rdb(path: Path) -> Iterable[tuple[str, str, str, str]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("USGS\t"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 5:
                continue
            yield fields[1], fields[2], fields[3], fields[4]


def scan_gdb_catalog(gdb: Path) -> list[str]:
    expected = [
        "NHDFlowline",
        "NHDPlusFlow",
        "PlusFlow",
        "NHDPlusCatchment",
        "NHDPlusEROMMA",
        "WBDHU4",
        "WBDHU8",
        "WBDHU12",
    ]
    found: set[str] = set()
    for path in gdb.glob("*.gdbtable"):
        payload = path.read_bytes()
        for name in expected:
            if name.encode("ascii") in payload or name.encode("utf-16le") in payload:
                found.add(name)
    return sorted(found)


def inspect_usgs(root: Path) -> dict[str, Any]:
    log("Inspecting Allegheny 0501 RDB records, station metadata, and NHDPlus catalog names")
    root, streamflow_files, station_inventory_path = allegheny_raw_inputs(root)
    counts: Counter[str] = Counter()
    missing_values: Counter[str] = Counter()
    start_by_site: dict[str, str] = {}
    end_by_site: dict[str, str] = {}
    qualifiers: Counter[str] = Counter()
    sample_rows: list[dict[str, str]] = []
    record_count = 0

    for path in streamflow_files:
        for site, date, raw_value, qualifier in parse_usgs_rdb(path):
            record_count += 1
            counts[site] += 1
            if raw_value.strip() == "":
                missing_values[site] += 1
            start_by_site[site] = min(start_by_site.get(site, date), date)
            end_by_site[site] = max(end_by_site.get(site, date), date)
            qualifiers[qualifier] += 1
            if len(sample_rows) < 5:
                sample_rows.append(
                    {"site_no": site, "date": date, "discharge": raw_value, "qualifier": qualifier}
                )

    expected_days: dict[str, int] = {}
    gap_rates: dict[str, float] = {}
    for site in counts:
        first = datetime.fromisoformat(start_by_site[site]).date()
        last = datetime.fromisoformat(end_by_site[site]).date()
        expected = (last - first).days + 1
        expected_days[site] = expected
        gap_rates[site] = 1.0 - counts[site] / expected

    station_frame = pd.read_csv(station_inventory_path, dtype={"site_no": str, "huc12": str})
    require_station_huc(station_frame, "0501")
    station_sample = station_frame.head(3).to_dict(orient="records")
    metadata_begin_dates = sorted(
        pd.to_datetime(station_frame["begin"], errors="coerce").dropna().dt.strftime("%Y-%m-%d").tolist()
    )
    metadata_end_dates = sorted(
        pd.to_datetime(station_frame["end"], errors="coerce").dropna().dt.strftime("%Y-%m-%d").tolist()
    )
    gdb = root / "hydrography" / "extracted" / "NHDPLUS_H_0501_HU4_GDB.gdb"
    gdb_files = list(gdb.rglob("*")) if gdb.exists() else []
    layer_names = scan_gdb_catalog(gdb) if gdb.exists() else []

    start_values = sorted(start_by_site.values())
    valid_lengths = list(counts.values())
    gap_values = list(gap_rates.values())
    return {
        "huc4": "0501",
        "basin_name": "Allegheny",
        "path": str(root),
        "inventory": file_inventory(root),
        "tree": bounded_tree(root),
        "streamflow_files": len(streamflow_files),
        "records": record_count,
        "sites_in_rdb": len(counts),
        "station_metadata_rows": len(station_frame),
        "station_metadata_columns": list(station_frame.columns),
        "station_metadata_sample": station_sample,
        "sample_observations": sample_rows,
        "time_start": min(start_by_site.values()) if start_by_site else None,
        "time_end": max(end_by_site.values()) if end_by_site else None,
        "nominal_frequency": "daily",
        "blank_discharge_value_count": int(sum(missing_values.values())),
        "qualifier_counts": dict(qualifiers),
        "rdb_observed_start_date_quantiles": {
            "min": start_values[0] if start_values else None,
            "q25": start_values[int(0.25 * (len(start_values) - 1))] if start_values else None,
            "median": start_values[int(0.50 * (len(start_values) - 1))] if start_values else None,
            "q75": start_values[int(0.75 * (len(start_values) - 1))] if start_values else None,
            "max": start_values[-1] if start_values else None,
        },
        "metadata_series_begin_quantiles": {
            "min": metadata_begin_dates[0] if metadata_begin_dates else None,
            "q25": metadata_begin_dates[int(0.25 * (len(metadata_begin_dates) - 1))] if metadata_begin_dates else None,
            "median": metadata_begin_dates[int(0.50 * (len(metadata_begin_dates) - 1))] if metadata_begin_dates else None,
            "q75": metadata_begin_dates[int(0.75 * (len(metadata_begin_dates) - 1))] if metadata_begin_dates else None,
            "max": metadata_begin_dates[-1] if metadata_begin_dates else None,
        },
        "metadata_series_end_range": {
            "min": metadata_end_dates[0] if metadata_end_dates else None,
            "max": metadata_end_dates[-1] if metadata_end_dates else None,
        },
        "rdb_left_censored_at_1990_count": sum(1 for value in start_by_site.values() if value == "1990-01-01"),
        "arrival_semantics_note": (
            "The main active-station acquisition window starts at 1990-01-01. For stations whose metadata "
            "begin precedes 1990, local RDB observations are left-censored; metadata begin and local-window "
            "arrival must be retained as separate fields."
        ),
        "valid_records_per_site": {
            "min": min(valid_lengths) if valid_lengths else None,
            "median": float(np.median(valid_lengths)) if valid_lengths else None,
            "max": max(valid_lengths) if valid_lengths else None,
        },
        "implicit_daily_gap_rate_per_site": {
            "min": min(gap_values) if gap_values else None,
            "median": float(np.median(gap_values)) if gap_values else None,
            "max": max(gap_values) if gap_values else None,
            "note": "Computed against each site's first-to-last inclusive daily calendar; absent days are not explicit RDB rows.",
        },
        "nhdplus_gdb": {
            "path": str(gdb),
            "file_count": sum(1 for path in gdb_files if path.is_file()),
            "bytes": sum(path.stat().st_size for path in gdb_files if path.is_file()),
            "confirmed_catalog_names": layer_names,
            "python_gdb_reader_available": bool(
                importlib.util.find_spec("fiona")
                or importlib.util.find_spec("osgeo")
                or importlib.util.find_spec("pyogrio")
            ),
            "reader_note": (
                "The catalog scan checks table names. Station-level topology requires a FileGDB reader "
                "and a validated station-to-flowline crosswalk."
            ),
        },
        "topology_available": bool(layer_names),
        "topology_note": "Directed river-network tables and WBD layers are present in the matching HUC4 0501 FileGDB.",
    }


def markdown_report(report: dict[str, Any]) -> str:
    evo = report["datasets"]["evoxxltraffic"]
    london = report["datasets"]["london_smart_meters"]
    uci = report["datasets"]["uci_electricity"]
    usgs = report["datasets"]["usgs_nhdplus"]
    lines = [
        "# Raw Data Inspection Report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "This is a read-only Stage 01 inspection. No raw value, timestamp, mask, node set, or graph was modified.",
        "",
        "## Executive summary",
        "",
        "| Dataset | Time span | Nominal frequency | Nodes/series observed | Missingness signal | Prior information |",
        "|---|---:|---:|---:|---|---|",
        (
            f"| EvoXXLTraffic | {evo['full_year']['time_start']} to {evo['full_year']['time_end']} | "
            f"5 min (PeMS); 60 min (tfNSW) | annual PeMS entries: {evo['full_year']['entries']} | "
            "full-year x is filled; cache masks preserve availability | yearly adjacency + coordinates |"
        ),
        (
            f"| London Smart Meters | {london['time_start']} to {london['time_end']} | 30 min | "
            f"{london['households_with_valid_observations']} households | "
            f"{london['missing_or_non_numeric_kwh']:,} missing/non-numeric rows | tariff attributes; no ACORN file found |"
        ),
        (
            f"| UCI Electricity | {uci['time_start']} to {uci['time_end']} | 15 min | "
            f"{uci['client_columns']} clients | {uci['missing_value_count']:,} NaN values; leading zeros encode arrival | none |"
        ),
        (
            f"| USGS + NHDPlus | {usgs['time_start']} to {usgs['time_end']} | daily | "
            f"{usgs['sites_in_rdb']} stations | absent dates are implicit gaps; qualifiers retained | directed river network + WBD |"
        ),
        "",
        "## EvoXXLTraffic",
        "",
        f"- Files: {evo['inventory']['file_count']:,}; bytes: {evo['inventory']['total_bytes']:,}.",
        f"- Full-year catalog entries: {evo['full_year']['entries']} across {len(evo['full_year']['districts'])} PeMS districts.",
        f"- Entry sensor counts: {evo['full_year']['sensor_count_per_entry']}.",
        f"- Coordinate files: {evo['coordinate_files']}; columns: {', '.join(evo['coordinate_columns'])}.",
        f"- Representative cache mask true fractions: {evo['cache_mask_true_fractions_sample_pems03_2001']}.",
        "- Important: full_year/x has already been filled. A preprocessing implementation must use sensor first appearance and cache availability masks rather than infer missingness from NaN values.",
        "",
        "## London Smart Meters",
        "",
        f"- Scan mode: {london['scan_mode']} ({london['csv_files_scanned']}/{london['csv_files_total']} CSV files).",
        f"- Rows scanned: {london['rows_scanned']:,}; households: {london['households_with_valid_observations']:,}.",
        f"- Columns: {london['columns']}.",
        f"- Arrival-time quantiles: {london['arrival_time_quantiles']}.",
        f"- Valid rows per household: {london['valid_rows_per_household']}.",
        f"- Tariff-group row counts: {london['tariff_group_row_counts']}.",
        f"- Missing/non-numeric KWH rows: {london['missing_or_non_numeric_kwh']:,} ({london['missing_or_non_numeric_kwh_fraction']:.6%}).",
        "- ACORN household classification metadata is not present. The available static/temporal prior is tariff membership and the Tariffs.xlsx schedule.",
        "",
        "## UCI Electricity",
        "",
        f"- Shape on disk: {uci['rows']:,} timestamps x {uci['client_columns']} clients.",
        f"- First-nonzero arrival index summary: {uci['first_nonzero_arrival_idx']}.",
        f"- All-zero clients: {uci['all_zero_clients']}; zero fraction over finite values: {uci['zero_value_fraction']:.6%}.",
        f"- Missing values parsed as NaN: {uci['missing_value_count']:,}.",
        "- No prior graph information is present; this dataset is suitable for a no-prior/dynamic-edge stress test.",
        "",
        "## USGS and NHDPlus HR",
        "",
        f"- RDB files: {usgs['streamflow_files']}; daily records: {usgs['records']:,}; unique sites: {usgs['sites_in_rdb']}.",
        f"- Metadata series-begin quantiles: {usgs['metadata_series_begin_quantiles']}.",
        f"- Local RDB observed-start quantiles: {usgs['rdb_observed_start_date_quantiles']}.",
        f"- RDB series left-censored at 1990-01-01: {usgs['rdb_left_censored_at_1990_count']}.",
        f"- Valid records per site: {usgs['valid_records_per_site']}.",
        f"- Implicit daily gap rates: {usgs['implicit_daily_gap_rate_per_site']}.",
        f"- Qualifier counts: {usgs['qualifier_counts']}.",
        f"- NHDPlus catalog names confirmed: {', '.join(usgs['nhdplus_gdb']['confirmed_catalog_names'])}.",
        f"- Python FileGDB reader available: {usgs['nhdplus_gdb']['python_gdb_reader_available']}. {usgs['nhdplus_gdb']['reader_note']}",
        "",
        "## Implications for Stage 02",
        "",
        "1. Node arrival must be derived per dataset using its real evidence: annual sensor first appearance and cache masks (Evo), first valid meter reading (London), first nonzero value (UCI), and first valid daily discharge (USGS).",
        "2. London requires stratified sampling before pivoting because the long table is much larger than the target 150--300 nodes.",
        "3. UCI must retain leading zeros as pre-arrival evidence while distinguishing them from post-arrival true zeros.",
        "4. USGS RDB omits absent dates, so daily reindexing must create mask=0 gaps; qualifiers should remain available for quality filtering decisions. Metadata series begin and local-window arrival must remain distinct because the active-station RDB download is left-censored at 1990.",
        "5. Evo full-year matrices are filled; missingness cannot be reconstructed from numeric values alone.",
        "6. Split indices and train-only normalization will be designed only after candidate node subsets satisfy max(arrival_idx) < test_start with sufficient L and H.",
        "7. NHDPlus topology extraction requires ArcPy or a compatible Fiona/GDAL/pyogrio environment; the active Python 3.12 environment currently has none of these readers.",
        "",
        "## Bounded directory trees",
        "",
    ]
    for name, dataset in report["datasets"].items():
        lines.extend([f"### {name}", "", "```text", *dataset["tree"], "```", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only inspection of four growing-graph raw datasets.")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--london-mode", choices=["sample", "full"], default="full")
    parser.add_argument(
        "--reuse-london-scan",
        action="store_true",
        help="Reuse the previous full London result while regenerating the other inspection sections.",
    )
    args = parser.parse_args()

    datasets_root = args.datasets_root.resolve()
    expected = {
        "evoxxltraffic": datasets_root / "evoxxltraffic",
        "london_smart_meters": datasets_root / "london_smart_meters",
        "uci_electricity": datasets_root / "uci_electricity",
        "usgs_nhdplus": datasets_root / "usgs_nhdplus",
    }
    missing = [name for name, path in expected.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing dataset directories: {missing}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    previous_report_path = REPORTS_DIR / "raw_data_inspection.json"
    london_result: dict[str, Any]
    if args.reuse_london_scan and previous_report_path.exists():
        previous = json.loads(previous_report_path.read_text(encoding="utf-8"))
        london_result = previous["datasets"]["london_smart_meters"]
        if london_result.get("scan_mode") != "full" or london_result.get("csv_files_scanned") != 168:
            raise ValueError("The cached London inspection is not a complete 168-file scan")
        log("Reusing the previously completed 168-file London full scan")
    else:
        london_result = inspect_london(expected["london_smart_meters"], args.london_mode)

    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "datasets_root": str(datasets_root),
        "inspection_mode": {"london": args.london_mode},
        "datasets": {
            "evoxxltraffic": inspect_evo(expected["evoxxltraffic"]),
            "london_smart_meters": london_result,
            "uci_electricity": inspect_uci(expected["uci_electricity"]),
            "usgs_nhdplus": inspect_usgs(expected["usgs_nhdplus"]),
        },
    }
    report["elapsed_seconds"] = time.time() - started
    safe_report = json_safe(report)
    json_path = REPORTS_DIR / "raw_data_inspection.json"
    md_path = REPORTS_DIR / "raw_data_inspection.md"
    json_path.write_text(json.dumps(safe_report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(markdown_report(safe_report), encoding="utf-8")
    log(f"Wrote {json_path}")
    log(f"Wrote {md_path}")
    log(f"Inspection completed in {report['elapsed_seconds']:.1f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

