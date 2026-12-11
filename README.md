# Growing-graph preprocessing

This project converts the four local raw datasets into one leakage-safe input
contract for multivariate forecasting on growing graphs.

## Run

From this directory, run the dataset scripts independently:

```powershell
python preprocess_evoxxltraffic.py
python preprocess_london_smart_meters.py
python preprocess_uci_electricity.py
python preprocess_usgs_nhdplus.py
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
- `node_meta.csv`: arrival, valid-history, post-arrival missingness, and
  early/mid/late group metadata;
- `scaler.npz`: global z-score parameters fitted only on training positions
  where `mask == 1`;
- `prior_adj.npz` when a real prior is available;
- `dataset_summary.json`: dimensions, split indices, coverage checks, group
  statistics, normalization scope, prior status, and source-specific notes.

USGS additionally emits `quality_codes.npy`. UCI deliberately emits no prior
adjacency.

## Dataset-specific semantics

- **EvoXXLTraffic**: node arrival is the first catalog year in the selected
  2021--2025 PEMS03 window. The official final-year graph is subset as the
  prior. Official full-year values are already filled, so original within-year
  reporting gaps cannot be reconstructed and this limitation is recorded.
- **London**: 240 households are arrival-stratified. Half-hour readings are
  summed to hourly values only when both slots are present. The tariff class
  supplies the attribute-similarity prior.
- **UCI Electricity**: arrival is the first nonzero observation. All scarce
  mid/late cohorts are retained and the abundant early cohort is sampled to
  240 clients. No prior graph is invented.
- **USGS/NHDPlus**: the daily window is 1990--2025. A coordinate/HUC spatial
  prior is used because the installed environment cannot read the local
  FileGDB topology. The acquisition window left-censors many old stations at
  1990; the summary records the resulting early-cohort concentration.

`save_standard_dataset` refuses to write a dataset when shape/finite checks,
pre-arrival mask semantics, unified test eligibility, minimum test coverage,
or the early-versus-late history gradient fail.

`verify_processed.py` independently recomputes these constraints, including the
train-only masked scaler statistics. It writes `reports/verification_report.json`
and, when the local HZMB wide CSV is available,
`reports/hzmb_alignment_report.md`.
