from pathlib import Path


def allegheny_raw_inputs(dataset_root: Path) -> tuple[Path, list[Path], Path]:
    """Resolve the 0501 inputs for the existing Allegheny benchmark."""
    basin = dataset_root / "allegheny_0501"
    if basin.is_dir():
        streamflow = basin / "streamflow"
        files = sorted((streamflow / "main").glob("allegheny_0501_*.rdb"))
        files += sorted((streamflow / "retired").glob("allegheny_0501_*.rdb"))
        inventory = basin / "station_metadata" / "allegheny_0501_daily_discharge_series_inventory.csv"
    else:
        basin = dataset_root
        files = sorted((basin / "streamflow").glob("upper_ohio_0501_*.rdb"))
        inventory = basin / "station_metadata" / "upper_ohio_0501_daily_discharge_series_inventory.csv"
    if not files:
        raise FileNotFoundError(f"No Allegheny 0501 RDB observations under {basin / 'streamflow'}")
    if not inventory.is_file():
        raise FileNotFoundError(f"Missing Allegheny 0501 station inventory: {inventory}")
    return basin, files, inventory
