"""Use the observed five-minute caches, never the filled annual series."""
import json
import numpy as np
import pandas as pd


def read(root, dates):
    entries = json.loads((root / "full_year/catalog.json").read_text(encoding="utf8"))["entries"]
    known, blocks = {}, []
    for entry in sorted(entries, key=lambda e: e["year"]):
        if entry["district"] != "PEMS03":
            continue
        year = entry["year"]
        ids = list(map(str, entry["sensor_ids"]))
        for key in ids:
            known.setdefault(key, int((pd.Timestamp(year, 1, 1) - dates[0]) / pd.Timedelta(hours=1)))
        if not dates[0].year <= year <= dates[-1].year:
            continue
        with np.load(root / f"caches/pems03/{year}/data.npz") as cache:
            times = pd.to_datetime(cache["timestamps"], unit="s")
            if list(cache["sensor_ids"].astype(str)) != ids or not times.equals(
                    pd.date_range(entry["start"], periods=len(times), freq="5min")):
                raise ValueError(f"Catalog mismatch: {year}")
            values = np.where(cache["observed"], cache["y"], np.nan)
            hours = values.reshape(-1, 12, len(ids)).mean(axis=1)
            blocks.append(pd.DataFrame(hours, index=times[::12], columns=ids))
    return pd.concat(blocks, verify_integrity=True).reindex(dates), known
