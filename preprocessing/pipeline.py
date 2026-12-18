from pathlib import Path

import pandas as pd

from .export import load, publish
from .readers import evoxxl, hzmb, london, uci, usgs

ROOT = Path(__file__).resolve().parents[1]
READERS = {
    "london_smart_meters": london.read,
    "usgs_nhdplus": usgs.read,
    "hzmb": hzmb.read,
    "uci_electricity": uci.read,
    "evoxxltraffic": evoxxl.read,
}


def settings(name):
    return load(ROOT / "configs" / f"{name}.json")


def build(name, source, output):
    config = settings(name)
    dates = pd.date_range(config["start"], periods=config["bounds"][-1], freq=config["frequency"])
    frame, known = READERS[name](source / name, dates)
    if not frame.index.equals(dates):
        raise ValueError("Grid does not match the configured timeline")
    publish(output, name, config, frame, known, source / name)
