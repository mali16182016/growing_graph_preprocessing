# Growing-graph preprocessing

This project converts HZMB and four external raw datasets into one leakage-safe input
contract for multivariate forecasting on growing graphs.

## Run

From this directory, run the dataset scripts independently:

```powershell
python preprocess_evoxxltraffic.py
python preprocess_london_smart_meters.py
python preprocess_uci_electricity.py
python preprocess_usgs_nhdplus.py
python preprocess_hzmb.py
python verify_processed.py
```

Paths and modeling parameters are centralized in `config.json`. Every script
also accepts `--datasets-root`, `--output-root`, and `--config`.

## Output contract

Each `processed/<dataset_name>/` contains:

- `values.npy`: finite `float32` values with zero only as the storage fill at
  invalid positions;
- `mask.npy`: binary observation mask; all positions before a node's
  `arrival_idx` are zero;
- `timestamps.npy`: a strictly increasing regular time grid;
- `node_meta.csv`: arrival, valid-history, post-arrival missingness, true
  arrival cohort, and balanced history-evaluation group metadata;
- `scaler.npz`: one mean/std/count vector per node, fitted only on that node's
  training positions where `mask == 1`;
- `prior_adj.npz` when a real prior is available;
- `dataset_summary.json`: dimensions, split indices, coverage checks, group
  statistics, normalization scope, prior status, and source-specific notes.

USGS additionally emits `quality_codes.npy`. UCI deliberately emits no prior
adjacency.

## Dataset-specific semantics

- **EvoXXLTraffic**: node arrival is the first catalog year in the selected
  2021--2025 PEMS03 window. Five-minute values are aggregated to complete-hour
  means, with a 168-hour lookback and 24-hour horizon. The official final-year
  graph is subset as the prior. Official full-year values are already filled,
  so original reporting gaps cannot be reconstructed and this limitation is
  recorded.
- **London**: 240 households are arrival-stratified. Half-hour readings are
  summed to hourly values only when both slots are present. The prior is a
  symmetric degree-capped (`k=8`) similarity graph built from training-only
  load statistics plus tariff code; the binary tariff no longer creates two
  dense cliques. Standardized static attributes are emitted separately.
- **UCI Electricity**: arrival is the first nonzero observation. All scarce
  cohorts are formed by node-count-optimized, tie-safe temporal cut points and
  sampled equally. Four 15-minute readings are averaged to complete hours. No
  prior graph is invented.
- **USGS/NHDPlus**: the daily window is 1990--2025. A coordinate/HUC spatial
  prior is used because the installed environment cannot read the local
  FileGDB topology. The acquisition window left-censors many old stations at
  1990; all pre-1990 local series are retired stations with zero overlap with
  test-eligible modern sites. The summary therefore marks true arrival-cohort
  inference as unsupported until additional histories or basins are acquired.
- **HZMB**: all 67 monitoring series remain on the daily grid. The verified
  engineering node order supplies a bidirectional chain prior. Mileage and
  geology attributes are not locally available, so geology-similarity edges
  are not fabricated.

`arrival_group` preserves true arrival-time cohorts without splitting tied
arrivals. `history_group` is a separate node-balanced ranking by valid history
length for statistically usable long/mid/short-history evaluation. UCI and
USGS retain strongly imbalanced true arrival cohorts, which must be reported as
a limitation even though their history-evaluation groups are balanced.

`save_standard_dataset` refuses to write a dataset when shape/finite checks,
pre-arrival mask semantics, arrival-before-training-end, minimum training and
pre-test history, unified test eligibility, minimum test coverage, or the
long-versus-short history gradient fail.

`verify_processed.py` independently recomputes these constraints, including the
train-only masked scaler statistics. It writes `reports/verification_report.json`
and, when the local HZMB wide CSV is available,
`reports/hzmb_alignment_report.md`.
