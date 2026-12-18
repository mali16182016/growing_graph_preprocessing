import pandas as pd


def read(root, dates):
    frame = pd.read_csv(root / "aligned_absolute_wide_deduplicated.csv", index_col="time", parse_dates=True)
    if not frame.index.equals(dates):
        raise ValueError("Unexpected HZMB calendar")
    return frame, {}
