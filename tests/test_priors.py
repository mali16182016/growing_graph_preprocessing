import numpy as np
import pytest

from preprocessing.export import digest, load
from preprocessing.pipeline import settings, READERS, ROOT
from preprocessing.priors import build_prior, induced_edges, downstream_stations
from preprocessing.validation import validate_edges


def test_design_permutation_and_determinism(tmp_path):
    ids = sorted(["CW1", "CE1", "unknown"] + [f"E{i}S{s}" for i in range(1, 34) for s in (1, 8)])
    before = ids.copy()
    for j in range(2):
        result = build_prior("hzmb", tmp_path, ids, settings("hzmb"))
        edges = result["edges"]
        validate_edges(edges, result["description"])
        np.savez(tmp_path / f"{j}.npz", **edges)
    assert digest(tmp_path / "0.npz") == digest(tmp_path / "1.npz")
    assert ids == before == [a["id"] for a in result["attrs"]]
    assert result["description"]["unmapped_node_count"] == 1
    u, v = edges["edge_index"]
    by_pair = {(ids[i], ids[k]): w for i, k, w in zip(u, v, edges["edge_weight"])}
    assert by_pair["CW1", "E1S1"] == by_pair["E1S1", "CW1"] == 1
    assert by_pair["E1S1", "E1S8"] == .5
    assert ids.index("unknown") not in edges["edge_index"]
    edges["edge_weight"][0] = np.inf
    with pytest.raises(ValueError):
        validate_edges(edges, result["description"])


def test_first_downstream_only():
    targets = downstream_stations(1, .25, {1: 2, 2: 3}, {1: [2]},
                                  {2: [(.25, "001"), (1., "002")]}, 1500)
    assert targets == {"001": 2.}


def test_visible_induced_graph():
    mask = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], bool)
    ij = np.array([[0, 1, 2], [1, 2, 0]])
    nodes, keep = induced_edges(mask, 1, ij)
    assert nodes.tolist() == [0, 1]
    assert keep.tolist() == [True, False, False]


@pytest.mark.parametrize("name", ["london_smart_meters", "uci_electricity", "evoxxltraffic"])
def test_absent_topology(name, tmp_path):
    result = build_prior(name, tmp_path, ["01"], settings(name))
    assert set(result) == {"description"}
    assert result["description"]["has_physical_prior"] is False


@pytest.mark.skipif(not (ROOT / "processed/protocol.json").exists(), reason="No local snapshot")
@pytest.mark.parametrize("name", READERS)
def test_published(name):
    base = ROOT / "processed"
    protocol = load(base / "protocol.json")
    assert protocol["exp2_authorized"] is True and protocol["d_split_embargo"] is True
    assert protocol["status"] == "DEV_READY_D_EMBARGOED"
    assert protocol["datasets"][name]["d_split_embargo"] is True
    prior = base / name / "optional_prior_meta"
    desc = load(prior / "description.json")
    ids = load(base / name / "ids.json")
    assert desc["node_count"] == len(ids)
    assert desc["ids_sha256"] == digest(base / name / "ids.json")
    assert desc["not_used_in_main_v2_selector"] is True
    if name in ("london_smart_meters", "uci_electricity"):
        assert not desc["has_physical_prior"]
        assert {p.name for p in prior.iterdir()} == {"description.json"}
        return
    attrs = load(prior / "node_prior_attrs.json")
    assert [r["id"] for r in attrs] == ids
    with np.load(prior / "edges.npz", allow_pickle=False) as data:
        validate_edges(data, desc)
        if name == "usgs_nhdplus":
            assert all(attrs[u]["huc4"] == attrs[v]["huc4"] for u, v in data["edge_index"].T)


@pytest.mark.parametrize("problem", ["bounds", "sorting", "channel", "negative"])
def test_reject_invalid_coo(problem):
    data = dict(edge_index=np.array([[0, 1], [1, 0]], dtype=np.int64), edge_weight=np.ones(2),
                edge_channel=np.zeros(2, dtype=np.int64), channel_names=np.array(["a"]))
    desc = dict(node_count=2, channels=["a"], edge_counts=dict(total=2, by_channel={"a": 2}))
    if problem == "bounds":
        data["edge_index"][0, 1] = 2
    elif problem == "sorting":
        data["edge_index"] = data["edge_index"][:, ::-1]
    elif problem == "channel":
        data["edge_channel"][0] = 1
    else:
        data["edge_weight"][0] = -.1
    with pytest.raises(ValueError):
        validate_edges(data, desc)


def test_dated_reference_excludes_future(tmp_path):
    import json
    import pandas as pd

    (tmp_path / "full_year").mkdir()
    (tmp_path / "coordinates").mkdir()
    entries = [dict(district="PEMS03", year=y, start=f"{y}-01-01", sensor_ids=[1, 2, 3, 4])
               for y in (2022, 2023)]
    (tmp_path / "full_year/catalog.json").write_text(json.dumps(dict(entries=entries)))
    pd.DataFrame(dict(year=[2022]*4, sensor_id=[1, 2, 3, 4], dated_lat=[0]*4, dated_lon=[0, .1, 10, .1],
                      dated_snapshot=["2021-12-31"]*3 + ["2022-01-02"])).to_csv(
        tmp_path / "coordinates/coordinates_PEMS03.csv.gz", index=False)
    name = "evoxxltraffic"
    result = build_prior(name, tmp_path, ["1", "2", "3", "4"], settings(name))
    assert result["description"]["mapped_node_count"] == 3
    assert result["edges"]["edge_index"].tolist() == [[0, 1], [1, 0]]
