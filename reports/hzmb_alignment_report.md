# HZMB alignment assessment

The comparison uses dimensionless arrival, test-buffer, history-gradient, and group-balance statistics. Sampling intervals remain domain-specific by design.

| Dataset | T | N | Frequency | Latest arrival / T | Test buffer / T | History gradient / T | Smallest group share | Assessment |
|---|---:|---:|---|---:|---:|---:|---:|---|
| HZMB reference | 2715 | 67 | 1D | 0.614 | 0.186 | 0.356 | 0.328 | Reference |
| london_smart_meters | 19864 | 240 | 1h | 0.617 | 0.183 | 0.145 | 0.333 | closest overall structural match to HZMB |
| evoxxltraffic | 43824 | 240 | 1h | 0.600 | 0.204 | 0.600 | 0.333 | complementary benchmark with moderate structural difference |
| uci_electricity | 35064 | 84 | 1h | 0.689 | 0.111 | 0.500 | 0.333 | complementary benchmark with moderate structural difference |
| usgs_nhdplus | 13149 | 45 | 1D | 0.660 | 0.140 | 0.573 | 0.333 | complementary benchmark with moderate structural difference |

## Decision

- **london_smart_meters** is the closest overall structural match under the recorded metrics.
- Domain-native sampling intervals should not be resampled merely to equal HZMB; fair comparison comes from consistent task semantics, chronological splits, masks, and normalized structural ratios.
- `history_group` is node-balanced by valid-history length for stable long/mid/short-history evaluation. `arrival_group` separately preserves true, tie-safe early/mid/late arrival cohorts.
- USGS combines Allegheny (0501) and Upper Ohio (0503). Window-start arrivals are left-censored and remain tied after spatial subsampling. Use the balanced history groups for primary subgroup comparisons; the observed-arrival cohorts are descriptive.
- UCI is now sampled equally from three tie-safe, node-count-optimized real arrival strata and is aggregated to hourly means.
- EvoXXLTraffic is an official prefilled continuous benchmark. Validation and test anchors have one lookback of isolation from earlier split targets. The original backward-fill risk and unknown observation mask still limit causal interpretation.
- No external dataset needs threshold retuning before modeling solely to imitate HZMB. Preserve the current diversity and use sensitivity experiments if matched arrival ratios are later required.

## HZMB boundary

HZMB is now standardized by `preprocess_hzmb.py` and verified under the same tensor, split, mask, per-node scaler, and prior-adjacency contract. The raw CSV is also audited read-only to confirm that processed T/N match the source.
