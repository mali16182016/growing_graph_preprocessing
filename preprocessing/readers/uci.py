import numpy as np
import pandas as pd


def read(root, dates):
    path, = root.rglob("LD2011_2014.txt")
    frame = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)
    if not frame.index.equals(pd.date_range(dates[0], periods=len(dates)*4, freq="15min")):
        raise ValueError("Unexpected UCI calendar")
    values = frame.to_numpy(float, copy=True)
    active = np.isfinite(values) & (values != 0)
    values[~np.maximum.accumulate(active, axis=0)] = np.nan
    hours = values.reshape(-1, 4, values.shape[1]).mean(axis=1)
    return pd.DataFrame(hours, index=dates, columns=frame.columns), {}
