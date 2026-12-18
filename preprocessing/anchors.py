"""Prefix-only eligibility. Labels and paired block counts are offline diagnostics."""
import csv
import numpy as np

FIELDS = "fold id b t L n is_return_slot gap is_global_empty gap_contains_global_empty labels display".split()


def events(mask, ids, known, width, horizon, bounds):
    first = np.full(len(ids), -1)
    last = first.copy()
    count = np.zeros(len(ids), dtype=int)
    strict = np.zeros(len(ids), dtype=bool)
    recent = np.zeros_like(count)
    prior = np.zeros_like(count)
    for fold, lo, hi in zip("ABCD", bounds, bounds[1:]):
        for t in range(lo, hi):
            valid = mask[t]
            new = valid & (first < 0)
            first[new] = t
            for j in np.flatnonzero(new):
                strict[j] = t > 0 and known.get(ids[j], t) >= t
            count += valid
            recent += valid
            if t >= width:
                recent -= mask[t - width]
                prior += mask[t - width]
            if t >= 2 * width:
                prior -= mask[t - 2 * width]
            arrived = int((new & strict).sum())
            if arrived:
                yield fold, t, arrived, None, False
            if t + horizon < hi:
                early = strict & (first >= lo) & (t - first < width) & (count <= max(1, width // 4))
                if early.any():
                    paired = bool(((recent > 0) & (prior > 0)).any())
                    for j in np.flatnonzero(early):
                        gap = t - last[j] - 1 if valid[j] and last[j] >= 0 else 0
                        yield fold, t, 0, (j, first[j], count[j], recent[j], gap), paired
            last[valid] = t


def write_anchors(path, mask, ids, known, config):
    width, horizon = config["W"], config["H"]
    stats = {f: dict(nodes=0, batches=0, anchors=0, paired_blocks=0) for f in "ABCD"}
    slots = {f: set() for f in stats}
    blank = ~mask.any(axis=1)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for fold, t, arrived, row, paired in events(mask, ids, known, width, horizon, config["bounds"]):
            summary = stats[fold]
            if arrived:
                summary["nodes"] += arrived
                summary["batches"] += 1
                continue
            j, b, total, recent, gap = row
            labels = mask[t + 1:t + horizon + 1, j].sum()
            summary["anchors"] += 1
            if paired and labels:
                slots[fold].add(b)
            if fold != "D":
                writer.writerow([fold, ids[j], b, t, total, recent, gap > 0, gap, blank[t],
                                 blank[t-gap:t].any(), labels, "early_return" if gap else "early_other"])
    for fold, times in slots.items():
        next_start = 0
        for b in sorted(times):
            if b >= next_start:
                stats[fold]["paired_blocks"] += 1
                next_start = b + width + horizon
    return stats
