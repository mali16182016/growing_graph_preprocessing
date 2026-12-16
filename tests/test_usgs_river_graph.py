import pandas as pd

from preprocessing_support.extract_usgs_river_graph import downstream_stations, matching_flow_links
from preprocess_usgs_nhdplus import reduce_old_cohort


def test_cross_huc_requires_real_flowing_links_and_matching_vpus():
    flows = pd.DataFrame(
        [
            (1, 2, "0501", "0501", 709),
            (2, 3, "0501", "0503", 709),
            (2, 3, "0501", "0503", 709),
            (3, 2, "0503", "0501", 713),
            (2, 4, "0501", "0503", 709),
            (1, 3, "0501", "0501", 709),
        ],
        columns=["FromNHDPID", "ToNHDPID", "FromVPUID", "ToVPUID", "Direction"],
    )
    graph, audit = matching_flow_links(flows, {1: "0501", 2: "0501", 3: "0503"})

    assert graph == {1: [2], 2: [3]}
    assert audit == {
        "valid_flowing_reach_links": 2,
        "excluded_flowing_rows_without_matching_hr_endpoints": 2,
        "cross_huc4_reach_links": 1,
    }


def test_station_tracing_uses_fractional_reaches_and_stops_each_branch():
    lengths = {1: 10.0, 2: 20.0, 3: 4.0, 4: 15.0, 5: 12.0}
    flow = {1: [2, 3], 2: [5], 3: [4], 4: [5]}
    gauges = {1: [(1.0, "source")], 2: [(3.0, "first"), (6.0, "farther")], 5: [(2.0, "other_branch")]}

    assert downstream_stations(1, 1.0, lengths, flow, gauges, 100.0) == {
        "first": 12.0,
        "other_branch": 30.0,
    }
    assert downstream_stations(2, 3.0, lengths, flow, gauges, 100.0) == {"farther": 3.0}
    assert downstream_stations(1, 1.0, lengths, flow, gauges, 20.0) == {"first": 12.0}


def test_old_cohort_subsampling_keeps_late_sites_and_is_order_invariant():
    sites = ["old_a", "old_b", "old_c", "new_a", "new_b"]
    eligibility = pd.DataFrame({"arrival_idx": [0, 0, 0, 1, 2]}, index=sites)
    coords = pd.DataFrame({"latitude": [40] * 5, "longitude": [-80, -81, -82, -80, -80]}, index=sites)

    assert reduce_old_cohort(eligibility, coords, minimum_nodes=3) == ["old_c", "new_a", "new_b"]
    assert reduce_old_cohort(eligibility.iloc[::-1], coords, minimum_nodes=3) == ["old_c", "new_a", "new_b"]
