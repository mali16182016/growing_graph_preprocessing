"""HZMB physical priors computed solely from design rules and node IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse


NODE_PATTERN = re.compile(r"E([1-9]\d*)S([1-8])")
SEGMENT_LENGTH_M = 22.5
JOINT_GAP_M = 1.0
REGIME_MAX_DEGREE = 4
PRIOR_TYPE = "hzmb_design_physical_max_of_three_relations"
RELATION_FILES = {
    "joint_adj": "prior_joint.npz",
    "intra_element_adj": "prior_intra.npz",
    "regime_adj": "prior_regime.npz",
}
FOUNDATION_REGIMES = ("cut_and_cover", "near_island_grouting", "transition_scp", "middle_direct")
ALIGNMENTS = ("island_cc", "straight", "curved")
STATIC_FEATURE_NAMES = (
    *(f"foundation_regime_{name}" for name in FOUNDATION_REGIMES),
    *(f"alignment_{name}" for name in ALIGNMENTS),
    "estimated_chainage_normalized",
)
DESIGN_SOURCES = {
    "foundation": {
        "source": "Su Quanke et al., TUST 121 (2022), article 104308, Table 5",
        "url": "https://doi.org/10.1016/j.tust.2021.104308",
        "boundary_convention": "Assign shared endpoints E6S2 and E30S4 to transition_scp.",
    },
    "alignment": {
        "project_design_reference": "Lin et al., TUST 120 (2022), article 104287",
        "url": "https://doi.org/10.1016/j.tust.2021.104287",
        "geometry_cross_check": "https://www.mdpi.com/2076-3417/12/13/6743#sec3dot1-applsci-12-06743",
        "curved_elements": [28, 33],
        "curve_radius_m": 5500,
    },
}


def design_position(node_id: str) -> tuple[int, int]:
    if node_id == "CW1":
        return 0, 1
    if node_id == "CE1":
        return 34, 1
    match = NODE_PATTERN.fullmatch(node_id)
    if match and int(match[1]) <= 33:
        return int(match[1]), int(match[2])
    raise ValueError(f"Unrecognized HZMB design node: {node_id}")


def foundation_regime(element: int, segment: int) -> str:
    position = element, segment
    if element in (0, 34):
        return "cut_and_cover"
    if position <= (1, 2) or position >= (33, 5):
        return "near_island_grouting"
    if position <= (6, 2) or position >= (30, 4):
        return "transition_scp"
    return "middle_direct"


def symmetric_adjacency(node_count: int, edges: list[tuple[int, int, float]]) -> sparse.csr_matrix:
    rows, columns, weights = [], [], []
    for left, right, weight in edges:
        rows.extend((left, right))
        columns.extend((right, left))
        weights.extend((weight, weight))
    return sparse.csr_matrix(
        (weights, (rows, columns)), shape=(node_count, node_count), dtype=np.float32,
    )


def relation_stats(matrix: sparse.csr_matrix) -> dict:
    degrees = matrix.getnnz(axis=1)
    return {
        "undirected_edges": int(matrix.nnz // 2),
        "degree": {"min": int(degrees.min()), "median": float(np.median(degrees)), "max": int(degrees.max())},
    }


@dataclass(frozen=True)
class DesignPrior:
    node_attributes: list[dict]
    static_features: np.ndarray
    relations: dict[str, sparse.csr_matrix]
    merged: sparse.csr_matrix
    regime_distance_scale_m: float


def build_design_prior(node_ids: list[str]) -> DesignPrior:
    positions = [design_position(node_id) for node_id in node_ids]
    if positions != sorted(set(positions)) or {element for element, _ in positions} != set(range(35)):
        raise ValueError("HZMB requires ordered, unique nodes covering CW1, elements E1-E33, and CE1")
    by_element: dict[int, list[int]] = {element: [] for element in range(35)}
    for index, (element, _) in enumerate(positions):
        by_element[element].append(index)
    node_count = len(positions)
    chainage = np.zeros(node_count, dtype=np.float64)
    for index, ((left_element, left_segment), (right_element, right_segment)) in enumerate(
        zip(positions, positions[1:]), start=1,
    ):
        distance = (right_segment - left_segment) * SEGMENT_LENGTH_M if left_element == right_element else JOINT_GAP_M
        chainage[index] = chainage[index - 1] + distance
    normalized_chainage = chainage / chainage[-1]
    regimes = [foundation_regime(*position) for position in positions]
    alignment = [
        "island_cc" if element in (0, 34) else "straight" if element <= 27 else "curved"
        for element, _ in positions
    ]
    attributes = [
        {
            "foundation_regime": regime,
            "alignment": line,
            "estimated_chainage_m": float(distance),
        }
        for regime, line, distance in zip(regimes, alignment, chainage)
    ]
    features = np.column_stack([
        *(np.asarray(regimes) == name for name in FOUNDATION_REGIMES),
        *(np.asarray(alignment) == name for name in ALIGNMENTS),
        normalized_chainage,
    ]).astype(np.float32)

    joint_edges = [(by_element[e][-1], by_element[e + 1][0], 1.0) for e in range(34)]
    intra_edges = []
    for element in range(1, 34):
        indices = by_element[element]
        if len(indices) >= 2:
            left, right = indices[0], indices[-1]
            delta = positions[right][1] - positions[left][1]
            intra_edges.append((left, right, min(0.8, 0.5 * 7.0 / delta)))

    physical_pairs = {(left, right) for left, right, _ in joint_edges + intra_edges}
    distances = [
        (chainage[right] - chainage[left], left, right)
        for left in range(node_count) for right in range(left + 1, node_count)
    ]
    scale = float(np.median([distance for distance, _, _ in distances if distance > 0]))
    candidates = sorted(
        (distance, left, right) for distance, left, right in distances
        if regimes[left] == regimes[right] and (left, right) not in physical_pairs
    )
    degrees = np.zeros(node_count, dtype=np.int64)
    regime_edges = []
    for distance, left, right in candidates:
        if degrees[left] < REGIME_MAX_DEGREE and degrees[right] < REGIME_MAX_DEGREE:
            regime_edges.append((left, right, 0.3 * np.exp(-distance / scale)))
            degrees[left] += 1
            degrees[right] += 1
    relations = {
        "joint_adj": symmetric_adjacency(node_count, joint_edges),
        "intra_element_adj": symmetric_adjacency(node_count, intra_edges),
        "regime_adj": symmetric_adjacency(node_count, regime_edges),
    }
    merged = relations["joint_adj"].maximum(relations["intra_element_adj"]).maximum(relations["regime_adj"])
    return DesignPrior(attributes, features, relations, merged, scale)
