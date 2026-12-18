import numpy as np
import pytest

from preprocessing.anchors import events
from preprocessing.export import scale
from preprocessing.pipeline import READERS, settings


@pytest.mark.parametrize("name", READERS)
def test_boundaries(name):
    spec = settings(name)
    edges = spec["bounds"]
    assert len(edges) == 5 and edges[0] == 0
    assert all(b - a > spec["H"] for a, b in zip(edges, edges[1:]))
    assert spec["d_split_embargo"] is True
    allowed = [] if name in {"uci_electricity", "evoxxltraffic"} else list("ABC")
    assert spec["allowed_splits_exp2"] == allowed


def collect(x):
    return list(events(x, ["old", "new", "known"], {"known": -1}, 8, 2, [0, 10, 20, 30, 40]))


def test_prefix_and_identity():
    mask = np.zeros((40, 3), bool)
    mask[:, 0] = True
    mask[11, 1:] = True
    mask[14, 1] = True
    records = collect(mask)
    rows = [(t, row) for _, t, _, row, _ in records if row]
    assert [t for t, _ in rows] == list(range(11, 18))
    assert rows[3][1] == (1, 11, 2, 2, 2)
    mask[15:] = True
    assert [r for r in collect(mask) if r[1] <= 14] == [r for r in records if r[1] <= 14]
    assert all(t + 2 < 20 for t, _ in rows)


def test_late_arrival_counts_but_has_no_mature_labels():
    mask = np.zeros((40, 3), bool)
    mask[18:, 1] = True
    assert collect(mask) == [("B", 18, 1, None, False)]


def test_scale_is_a_only():
    x = np.array([[0, np.nan], [2, 4], [999, 999]])
    assert scale(x, 2) == {"mean": 2, "sd": np.std([0, 2, 4])}
    with pytest.raises(ValueError):
        scale(x, 1)
