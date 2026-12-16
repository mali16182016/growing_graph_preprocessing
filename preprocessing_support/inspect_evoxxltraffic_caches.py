"""Inspect local EvoXXLTraffic cache coverage and original target masks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data_audit.readers import numpy_headers
from .utils import DEFAULT_DATASETS_ROOT


def timestamp_iso(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def inspect_caches(root: Path, district: str, years: list[int], *, verbose: bool = False) -> dict:
    snapshots, gaps, missing_years = [], [], []
    previously_seen: set[int] = set()
    previous_ids: set[int] = set()
    for year in years:
        directory = root / "caches" / district.lower() / str(year)
        data_file, graph_file = directory / "data.npz", directory / "graph.npz"
        if not data_file.is_file() or not graph_file.is_file():
            missing_years.append(year)
            if verbose:
                print(f"{year}: data.npz={data_file.is_file()}, graph.npz={graph_file.is_file()}")
            continue

        data_headers, graph_headers = numpy_headers(data_file), numpy_headers(graph_file)
        if verbose:
            print(f"\n{year} {directory}")
            for name, headers in (("data.npz", data_headers), ("graph.npz", graph_headers)):
                print(name)
                for key, header in headers.items():
                    print(f"  {key}: shape={tuple(header['shape'])}, dtype={header['dtype']}")
        with np.load(data_file, allow_pickle=False) as data, np.load(graph_file, allow_pickle=False) as graph:
            if not {"sensor_ids", "timestamps", "y", "observed"} <= set(data.files):
                raise ValueError(f"{data_file} is missing required target/mask/time/ID arrays")
            sensor_ids, times = data["sensor_ids"], data["timestamps"]
            if (
                sensor_ids.ndim != 1 or not np.issubdtype(sensor_ids.dtype, np.integer)
                or len(np.unique(sensor_ids)) != len(sensor_ids)
            ):
                raise ValueError(f"{data_file} contains invalid sensor IDs")
            if times.ndim != 1 or not np.issubdtype(times.dtype, np.integer) or len(times) < 2:
                raise ValueError(f"{data_file} must have a one-dimensional UNIX-seconds timeline")
            differences = np.diff(times)
            step = int(differences[0])
            if step <= 0 or np.any(differences != step):
                raise ValueError(f"{data_file} does not have a regular positive time grid")
            y, observed = data["y"], data["observed"]
            if y.shape != (len(times), len(sensor_ids)) or observed.shape != y.shape:
                raise ValueError(f"{data_file} has misaligned targets, IDs or observation mask")
            if not np.isin(observed, [0, 1]).all() or not np.isfinite(y[observed == 1]).all():
                raise ValueError(f"{data_file} has a non-binary mask or nonfinite observed targets")
            if (
                not {"sensor_ids", "x"} <= set(graph.files)
                or not np.array_equal(graph["sensor_ids"], sensor_ids)
                or graph_headers["x"]["shape"] != [len(sensor_ids), len(sensor_ids)]
            ):
                raise ValueError(f"{graph_file} graph dimensions or ID order do not match data")
            bounds = data["bounds"].tolist() if "bounds" in data.files else None
        ids = set(map(int, sensor_ids))
        start, last = int(times[0]), int(times[-1])
        result = {
            "year": year, "rows": len(times), "sensors": len(ids),
            "start": timestamp_iso(start), "end_inclusive": timestamp_iso(last),
            "start_unix_seconds": start, "end_unix_seconds": last, "interval_seconds": step,
            "observed_fraction": float(np.count_nonzero(observed) / observed.size),
            "official_bounds": bounds, "input_availability_mask": "available" in data_headers,
            "retained_from_previous": len(ids & previous_ids) if snapshots else None,
            "new_in_inspected_window": len(ids - previously_seen),
            "returning": len((ids & previously_seen) - previous_ids),
            "absent_from_previous": len(previous_ids - ids) if snapshots else None,
        }
        if snapshots:
            previous = snapshots[-1]
            gap_seconds = start - previous["end_unix_seconds"] - previous["interval_seconds"]
            gaps.append({
                "left_year": previous["year"], "right_year": year, "gap_seconds": gap_seconds,
                "gap_days": gap_seconds / 86400,
                "unobserved_slots": gap_seconds // step if gap_seconds >= 0 and gap_seconds % step == 0 else None,
            })
        snapshots.append(result)
        previously_seen.update(ids)
        previous_ids = ids
        if verbose:
            print(
                f"  {result['start']} through {result['end_inclusive']}; "
                f"{result['rows']} rows, {result['sensors']} sensors, "
                f"observed={result['observed_fraction']:.2%}, "
                f"retained={result['retained_from_previous']}, new={result['new_in_inspected_window']}, "
                f"returning={result['returning']}, absent={result['absent_from_previous']}"
            )
    contiguous = (
        len(snapshots) >= 2 and not missing_years
        and len({snapshot["interval_seconds"] for snapshot in snapshots}) == 1
        and all(gap["gap_seconds"] == 0 for gap in gaps)
    )
    if verbose:
        for gap in gaps:
            print(f"{gap['left_year']} to {gap['right_year']}: {gap['gap_days']:g} unsampled days")
        print(f"Continuous multi-year cache coverage: {contiguous}")
    return {
        "requested_years": years, "missing_years": missing_years, "snapshots": snapshots,
        "gaps": gaps, "continuous_multi_year_coverage": contiguous,
        "true_target_mask_key": "observed" if snapshots else None,
        "input_availability_mask_key": "available" if any(s["input_availability_mask"] for s in snapshots) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--district", default="PEMS03")
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2025)
    args = parser.parse_args()
    if args.end_year < args.start_year:
        parser.error("--end-year must be at least --start-year")
    result = inspect_caches(
        args.datasets_root / "evoxxltraffic", args.district,
        list(range(args.start_year, args.end_year + 1)), verbose=True,
    )
    return 0 if result["snapshots"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
