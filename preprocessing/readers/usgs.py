"""Daily discharge from RDB and CSV, with retrospective inventory evidence."""
import pandas as pd


def records(path):
    if path.suffix == ".rdb":
        with path.open(encoding="utf8") as stream:
            rows = [line.rstrip("\r\n").split("\t")[1:4] for line in stream if line.startswith("USGS\t")]
        data = pd.DataFrame(rows, columns=["id", "date", "flow"])
    else:
        raw = pd.read_csv(path, dtype=str)
        if not (raw.parameter_code.eq("00060") & raw.statistic_id.eq("00003")).all():
            raise ValueError(f"Unexpected series: {path}")
        data = pd.DataFrame(dict(id=raw.monitoring_location_id.str.removeprefix("USGS-"),
                                 date=raw.time, flow=raw.value))
    data["date"] = pd.to_datetime(data.date)
    data["flow"] = pd.to_numeric(data.flow, errors="coerce")
    return data


def read(root, dates):
    inventory = pd.concat(pd.read_csv(p, dtype=str)
                          for p in sorted(root.glob("*/station_metadata/*inventory.csv")))
    begin = pd.to_datetime(inventory.begin, format="mixed", utc=True).dt.tz_localize(None).dt.normalize()
    earliest = begin.groupby(inventory.site_no).min()
    known = {key: int((date - dates[0]).days) for key, date in earliest.items() if pd.notna(date)}
    data = pd.concat(records(p) for p in sorted(root.glob("*/streamflow/*/*")))
    ids = sorted(set(inventory.site_no) | set(data.id))
    return data.pivot(index="date", columns="id", values="flow").reindex(index=dates, columns=ids), known
