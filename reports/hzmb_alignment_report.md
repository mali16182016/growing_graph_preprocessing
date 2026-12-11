# HZMB alignment assessment

The comparison uses dimensionless arrival, test-buffer, history-gradient, and group-balance statistics. Sampling intervals remain domain-specific by design.

| Dataset | T | N | Frequency | Latest arrival / T | Test buffer / T | History gradient / T | Smallest group share | Assessment |
|---|---:|---:|---|---:|---:|---:|---:|---|
| HZMB reference | 2715 | 67 | 1D | 0.614 | 0.186 | 0.356 | 0.328 | Reference |
| london_smart_meters | 19864 | 240 | 1h | 0.617 | 0.183 | 0.146 | 0.325 | closest overall structural match to HZMB |
| uci_electricity | 140256 | 240 | 15min | 0.689 | 0.111 | 0.415 | 0.037 | deliberate stress benchmark rather than an HZMB-matched replica |
| usgs_nhdplus | 13149 | 52 | 1D | 0.771 | 0.030 | 0.753 | 0.038 | deliberate stress benchmark rather than an HZMB-matched replica |
| evoxxltraffic | 525888 | 240 | 5min | 0.800 | 0.004 | 0.800 | 0.108 | deliberate stress benchmark rather than an HZMB-matched replica |

## Decision

- **london_smart_meters** is the closest overall structural match under the recorded metrics.
- Domain-native sampling intervals should not be resampled merely to equal HZMB; fair comparison comes from consistent task semantics, chronological splits, masks, and normalized structural ratios.
- EvoXXLTraffic's very short latest-arrival-to-test buffer is intentionally an aggressive cold-start stress condition, not a defect to hide.
- UCI and USGS have naturally imbalanced arrival cohorts. Report per-group node counts beside metrics; USGS late-group results in particular should be treated as descriptive because the raw acquisition window is left-censored at 1990.
- No external dataset needs threshold retuning before modeling solely to imitate HZMB. Preserve the current diversity and use sensitivity experiments if matched arrival ratios are later required.

## HZMB boundary

HZMB currently has no standardized `dataset_summary.json`. Its values above were derived read-only from `aligned_absolute_wide_deduplicated.csv` with a nominal 80% test boundary. HZMB still needs its own leakage-safe preprocessing before a final model-ready equivalence claim.
