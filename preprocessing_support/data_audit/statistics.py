"""Descriptive history and time-axis statistics for bounded scans."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def distribution(values) -> dict | None:
    values = np.asarray(list(values), dtype=np.float64)
    if not values.size:
        return None
    return {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}


def span(dates) -> list | None:
    dates = pd.DatetimeIndex(dates).dropna()
    return [dates.min().isoformat(), dates.max().isoformat()] if len(dates) else None


def cadence(counter: Counter) -> dict | None:
    if not counter:
        return None
    value, count = counter.most_common(1)[0]
    return {"modal_seconds": value / 1e9, "modal_count": count, "positive_intervals": sum(counter.values())}


def wide_statistics(
    path: Path, columns: list[str], limit: int, chunk_rows: int, *, uci: bool = False,
) -> dict:
    frames = pd.read_csv(path, sep=";" if uci else ",", decimal="," if uci else ".",
                         chunksize=chunk_rows, nrows=limit + 1)
    n = len(columns) - 1
    first, last = np.full(n, -1), np.full(n, -1)
    first_nonzero, last_nonzero = np.full(n, -1), np.full(n, -1)
    first_dates, last_dates, first_nonzero_dates = (np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]") for _ in range(3))
    count, zeros, before, through_last = (np.zeros(n, dtype=np.int64) for _ in range(4))
    seen: set[int] = set()
    steps: Counter = Counter()
    previous = None
    rows = bad_times = duplicates = decreasing = 0
    truncated = False
    for frame in frames:
        if rows + len(frame) > limit:
            truncated = True
            frame = frame.iloc[:limit - rows]
        if frame.empty:
            break
        dates = pd.DatetimeIndex(pd.to_datetime(frame.iloc[:, 0], format="mixed", errors="coerce"))
        bad_times += int(dates.isna().sum())
        parsed = dates.dropna().as_unit("ns").asi8
        if parsed.size:
            duplicates += len(parsed)
            seen_before = len(seen)
            seen.update(map(int, parsed))
            duplicates -= len(seen) - seen_before
            diffs = np.diff(parsed) if previous is None else np.diff(parsed, prepend=previous)
            decreasing += int((diffs < 0).sum())
            unique, frequencies = np.unique(diffs[diffs > 0], return_counts=True)
            steps.update({int(key): int(value) for key, value in zip(unique, frequencies)})
            previous = int(parsed[-1])
        numeric = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(numeric) & (~dates.isna())[:, None]
        zero = valid & (numeric == 0)
        nz = valid & ~zero
        col = np.arange(n)
        valid_first = np.argmax(valid, axis=0)
        use_first = (first < 0) & valid.any(axis=0)
        first[use_first] = rows + valid_first[use_first]
        use_last = valid.any(axis=0)
        valid_last = len(frame) - 1 - np.argmax(valid[::-1], axis=0)
        last[use_last] = rows + valid_last[use_last]
        sample_times = dates.to_numpy(dtype="datetime64[ns]")
        first_dates[use_first] = sample_times[valid_first[use_first]]
        last_dates[use_last] = sample_times[valid_last[use_last]]
        if uci:
            by_step = np.cumsum(zero, axis=0)
            nz_first = np.argmax(nz, axis=0)
            nz_last = len(frame) - 1 - np.argmax(nz[::-1], axis=0)
            has_nz = nz.any(axis=0)
            new = (first_nonzero < 0) & has_nz
            first_nonzero[new] = rows + nz_first[new]
            first_nonzero_dates[new] = sample_times[nz_first[new]]
            before[new] = (zeros + by_step[nz_first, col])[new]
            last_nonzero[has_nz] = rows + nz_last[has_nz]
            through_last[has_nz] = (zeros + by_step[nz_last, col])[has_nz]
        count += valid.sum(axis=0)
        zeros += zero.sum(axis=0)
        rows += len(frame)
    known = first >= 0
    result = {
        "scope": "bounded prefix" if truncated else "full file",
        "rows": rows, "nodes": n, "node_ids_unique": len(set(columns[1:])) == n,
        "time_range": span(pd.to_datetime([min(seen), max(seen)], unit="ns")) if seen else None,
        "cadence": cadence(steps), "duplicate_timestamps": duplicates, "invalid_timestamps": bad_times,
        "decreasing_time_steps": decreasing, "all_empty_nodes": int((~known).sum()),
        "valid_cells": int(count.sum()), "finite_zero_cells": int(zeros.sum()),
        "valid_history_per_node": distribution(count[known]),
        "distinct_first_valid_rows": int(np.unique(first[known]).size),
        "leading_missing_cells": int(first[known].sum()),
        "internal_missing_cells": int((last[known] - first[known] + 1 - count[known]).sum()),
        "trailing_missing_cells": int((rows - 1 - last[known]).sum()),
        "per_node_first_valid_time": dict(zip(columns[1:], iso_times(first_dates))),
        "per_node_last_valid_time": dict(zip(columns[1:], iso_times(last_dates))),
    }
    if uci:
        nonzero = first_nonzero >= 0
        result.update(
            all_zero_series=int(((zeros == count) & known).sum()),
            leading_zero_cells=int(before[nonzero].sum()),
            internal_zero_cells=int((through_last[nonzero] - before[nonzero]).sum()),
            trailing_zero_cells=int((zeros[nonzero] - through_last[nonzero]).sum()),
            distinct_first_nonzero_rows=int(np.unique(first_nonzero[nonzero]).size),
            per_node_first_nonzero_row=dict(zip(columns[1:], map(int, first_nonzero))),
            per_node_first_nonzero_time=dict(zip(columns[1:], iso_times(first_nonzero_dates))),
        )
    return result


def iso_times(values: np.ndarray) -> list[str | None]:
    return [None if np.isnat(value) else pd.Timestamp(value).isoformat() for value in values]


class LongStatistics:
    """Bounded per-node and site/time counts for long observations."""

    def __init__(self) -> None:
        self.rows = self.valid_rows = self.zero_rows = self.non_numeric_rows = self.invalid_dates = 0
        self.duplicates = 0
        self.nodes: set[str] = set()
        self.seen: set[tuple] = set()
        self.first: dict = {}
        self.last: dict = {}
        self.count: Counter = Counter()
        self.groups: Counter = Counter()
        self.date_min = self.date_max = None
        self.cadences: Counter = Counter()

    def update(self, ids: pd.Series, dates: pd.Series, values: pd.Series, groups: pd.Series | None = None) -> None:
        ids = ids.fillna("").astype(str).str.strip()
        dates = pd.to_datetime(dates, errors="coerce", format="mixed")
        values = pd.to_numeric(values.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
        finite = np.isfinite(values)
        has_key = dates.notna() & ids.ne("")
        valid = finite & has_key
        self.rows += len(ids)
        self.valid_rows += int(valid.sum())
        self.zero_rows += int((valid & values.eq(0)).sum())
        self.non_numeric_rows += int((~finite).sum())
        self.invalid_dates += int(dates.isna().sum())
        self.nodes.update(ids.loc[ids.ne("")])
        if dates.notna().any():
            first, last = dates.min(), dates.max()
            self.date_min = first if self.date_min is None else min(first, self.date_min)
            self.date_max = last if self.date_max is None else max(last, self.date_max)
        if groups is not None:
            self.groups.update({str(k): int(v) for k, v in groups.fillna("").value_counts().items()})
        key_frame = pd.DataFrame({"node": ids[has_key], "date": dates[has_key]})
        count_before = len(self.seen)
        self.seen.update(key_frame.itertuples(index=False, name=None))
        self.duplicates += len(key_frame) - len(self.seen) + count_before
        scan = pd.DataFrame({"node": ids[valid], "date": dates[valid]})
        by_node = scan.groupby("node")["date"]
        for key, value in by_node.min().items():
            self.first[key] = min(value, self.first.get(key, value))
        for key, value in by_node.max().items():
            self.last[key] = max(value, self.last.get(key, value))
        self.count.update({key: int(value) for key, value in by_node.size().items()})
        differences = scan.sort_values(["node", "date"]).groupby("node")["date"].diff()
        positive = differences[differences > pd.Timedelta(0)].astype("timedelta64[ns]").astype("int64")
        self.cadences.update({int(key): int(value) for key, value in positive.value_counts().items()})

    def summary(self, scope: str) -> dict:
        return {
            "scope": scope, "rows": self.rows, "nodes_observed": len(self.nodes),
            "nodes_with_valid_observations": len(self.count), "valid_rows": self.valid_rows,
            "finite_zero_rows": self.zero_rows, "invalid_or_missing_value_rows": self.non_numeric_rows,
            "invalid_time_rows": self.invalid_dates, "repeated_node_time_rows": self.duplicates,
            "time_range": span([self.date_min, self.date_max]),
            "cadence_within_chunks": cadence(self.cadences),
            "valid_history_per_node": distribution(self.count.values()),
            "distinct_first_valid_times": len(set(self.first.values())),
            "first_valid_time_range": span(self.first.values()), "last_valid_time_range": span(self.last.values()),
            "group_row_counts": dict(self.groups),
            "per_node_observed_bounds": {
                key: {"first_valid": self.first[key].isoformat(), "last_valid": self.last[key].isoformat(),
                      "valid_row_count": self.count[key]}
                for key in sorted(self.count)
            },
        }
