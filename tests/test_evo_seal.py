import numpy as np

from preprocess_evoxxltraffic import inspect_boundary
from preprocessing_support.utils import chronological_splits


def test_evaluation_gap_keeps_both_lookbacks_out_of_prior_targets():
    splits = chronological_splits(200, np.array([20]), 10, 4, evaluation_gap_steps=10)
    assert splits == {"train_end": 140, "val_start": 150, "val_end": 160, "test_start": 170, "test_end": 200}
    assert splits["val_start"] - 10 == splits["train_end"]
    assert splits["test_start"] - 10 == splits["val_end"]
    assert "val_start" not in chronological_splits(200, np.array([20]), 10, 4)


def test_boundary_scan_tracks_exact_runs_and_distinguishes_masked_zeros():
    values = np.array([[1, 0, 0], [7, 0, 0], [7, 0, 0], [7, 0, 0], [2, 0, 0]])
    mask = np.ones_like(values)
    mask[1:3, 2] = 0
    report = inspect_boundary(values, mask, np.array(list("abcde")), [10, 11, 12], 2, 3)
    assert report["crossing_constant_runs"] == 2
    assert report["zero_crossing_runs"] == 1
    assert report["nonzero_crossing_runs"] == 1
    runs = {run["node_id"]: run for run in report["runs_spanning_at_least_one_lookback"]}
    assert runs["10"]["left_hours"] == 1
    assert runs["10"]["right_hours"] == 2
    assert runs["11"]["span_hours"] == 5
