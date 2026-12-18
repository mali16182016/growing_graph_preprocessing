"""London Std households. Duplicate slots are invalid even across CSV boundaries."""
import numpy as np
import pandas as pd


def read(root, dates):
    size = len(dates) * 2
    tariffs, meters = {}, {}
    files = sorted((root / "raw").rglob("*.csv"))
    for number, path in enumerate(files, 1):
        for chunk in pd.read_csv(path, chunksize=400000, na_values=["Null", " Null ", "Null "]):
            chunk.columns = ["id", "tag", "time", "value"]
            times = pd.to_datetime(chunk.time, format="%Y-%m-%d %H:%M:%S.%f")
            slots = ((times - dates[0]) / pd.Timedelta(minutes=30)).to_numpy()
            valid = (slots >= 0) & (slots < size) & (slots == np.floor(slots))
            values = pd.to_numeric(chunk.value, errors="coerce").to_numpy(float)
            slots = np.where(valid, slots, 0).astype(int)
            # Keep tariff identities even when every timestamp is off-grid.
            for key, group in chunk.groupby("id", sort=False).indices.items():
                tags = chunk.tag.iloc[group].fillna("MISSING").str.strip().unique()
                if len(tags) != 1 or tariffs.setdefault(key, tags[0]) != tags[0]:
                    raise ValueError("Tariff changed within the observation period")
                if tags[0] != "Std":
                    continue
                if key not in meters:
                    meters[key] = np.full(size, np.nan), np.zeros(size, np.int32)
                row, counts = meters[key]
                group = group[valid[group]]
                np.add.at(counts, slots[group], 1)
                row[slots[group]] = values[group]
        if number % 20 == 0:
            print(f"London {number}/{len(files)}", flush=True)

    ids = sorted(meters)
    hourly = np.empty((len(ids), len(dates)))
    for index, key in enumerate(ids):
        row, counts = meters.pop(key)
        row[(counts != 1) | (row < 0) | ~np.isfinite(row)] = np.nan
        hourly[index] = row.reshape(-1, 2).sum(axis=1)
    return pd.DataFrame(hourly.T, index=dates, columns=ids), {}
