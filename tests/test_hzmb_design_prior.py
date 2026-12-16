import numpy as np

from preprocessing_support.hzmb_design_prior import (
    REGIME_MAX_DEGREE,
    STATIC_FEATURE_NAMES,
    build_design_prior,
    foundation_regime,
    relation_stats,
)


def test_design_foundation_boundaries():
    expected = {
        (0, 1): "cut_and_cover",
        (1, 1): "near_island_grouting",
        (1, 2): "near_island_grouting",
        (1, 3): "transition_scp",
        (1, 5): "transition_scp",
        (6, 1): "transition_scp",
        (6, 2): "transition_scp",
        (6, 3): "middle_direct",
        (6, 8): "middle_direct",
        (30, 1): "middle_direct",
        (30, 3): "middle_direct",
        (30, 4): "transition_scp",
        (30, 8): "transition_scp",
        (33, 1): "transition_scp",
        (33, 4): "transition_scp",
        (33, 5): "near_island_grouting",
        (33, 6): "near_island_grouting",
        (34, 1): "cut_and_cover",
    }
    assert {position: foundation_regime(*position) for position in expected} == expected


def test_design_three_relations_chainage_and_static_features():
    endpoints = {1: 5, 26: None, 33: 6}
    nodes = ["CW1"]
    for element in range(1, 34):
        nodes.append(f"E{element}S1")
        endpoint = endpoints.get(element, 8)
        if endpoint is not None:
            nodes.append(f"E{element}S{endpoint}")
    nodes.append("CE1")
    idx = {node: index for index, node in enumerate(nodes)}
    design = build_design_prior(nodes)
    joint, intra, regime = design.relations.values()
    assert relation_stats(joint)["undirected_edges"] == 34
    assert relation_stats(intra)["undirected_edges"] == 32
    assert joint[idx["E1S5"], idx["E2S1"]] == 1.0
    assert joint[idx["E26S1"], idx["E27S1"]] == 1.0
    assert intra[idx["E1S1"], idx["E1S5"]] == np.float32(0.8)
    assert intra[idx["E3S1"], idx["E3S8"]] == 0.5
    assert intra.getnnz(axis=1)[idx["E26S1"]] == 0
    assert regime[0, -1] > 0
    assert regime.getnnz(axis=1).max() <= REGIME_MAX_DEGREE
    assert 0 < regime.data.min() <= regime.data.max() <= 0.3
    assert joint.multiply(intra).nnz == 0
    assert regime.multiply(joint + intra).nnz == 0
    for row, col in zip(*regime.nonzero()):
        assert design.node_attributes[row]["foundation_regime"] == design.node_attributes[col]["foundation_regime"]
    for matrix in design.relations.values():
        assert (matrix != matrix.T).nnz == 0
        assert not matrix.diagonal().any()
    assert (design.merged != joint.maximum(intra).maximum(regime)).nnz == 0

    chainage = np.asarray([row["estimated_chainage_m"] for row in design.node_attributes])
    assert chainage[:4].tolist() == [0.0, 1.0, 91.0, 92.0]
    assert chainage[idx["E3S8"]] - chainage[idx["E3S1"]] == 157.5
    assert design.node_attributes[idx["E27S1"]]["alignment"] == "straight"
    assert design.node_attributes[idx["E28S1"]]["alignment"] == "curved"
    assert design.static_features.shape == (67, 8)
    assert design.static_features.dtype == np.float32
    assert STATIC_FEATURE_NAMES[-1] == "estimated_chainage_normalized"
    np.testing.assert_array_equal(design.static_features[:, :4].sum(axis=1), np.ones(67))
    np.testing.assert_array_equal(design.static_features[:, 4:7].sum(axis=1), np.ones(67))
    np.testing.assert_allclose(design.static_features[:, -1], chainage / chainage[-1])
