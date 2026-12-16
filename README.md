# Growing-graph preprocessing

This project converts HZMB and four external raw datasets into one leakage-safe input
contract for multivariate forecasting on growing graphs.

## Run

Before first-time preprocessing or after a raw-data change, run the
read-only inspection from this directory.

```powershell
python inspect_raw_data.py
```

It inspects EvoXXLTraffic, London, UCI and Allegheny 0501 and writes
`reports/raw_data_inspection.md` and `reports/raw_data_inspection.json`.
Preprocessing reads the raw files directly, so an existing inspection is
sufficient when reproducing the same frozen raw inputs. If only the USGS
acquisition changed, use the targeted basin audit below. If the complete
London scan already covers the same raw snapshot, use
`python inspect_raw_data.py --reuse-london-scan` to refresh the other
inspection sections.

Then run the dataset scripts and verify the outputs.

```powershell
python preprocess_evoxxltraffic.py
python preprocess_london_smart_meters.py
python preprocess_uci_electricity.py
python preprocess_usgs_nhdplus.py
python preprocess_hzmb.py
python verify_processed.py
```

The preprocessing scripts accept `--datasets-root`, `--output-root`, and
`--config`. Modeling parameters are in `config.json`.
Use a separate output root to reproduce a frozen benchmark.

## USGS basin audit

```powershell
python audit_usgs_basins.py
python preprocess_usgs_nhdplus.py --output-root .\processed_rebuild
```

The current raw-data layout places Allegheny under
`datasets/usgs_nhdplus/allegheny_0501` and Upper Ohio under
`datasets/usgs_nhdplus/upper_ohio_0503`. The existing `usgs_nhdplus`
benchmark is built from Allegheny 0501 RDB files. Its spatial prior uses
station coordinates and HUC8 membership.

`audit_usgs_basins.py` checks the 0503 acquisition manifest, station, series,
units and dates and applies the same daily eligibility screen to both basins.
The local 0503 acquisition yields 42 eligible stations against the current
45-station minimum. Both basins have true arrival cohorts smaller than 15.
See the [current USGS basin audit](reports/usgs_basin_audit.md) for counts and
FileGDB provenance. The older raw inspection reports record the original
acquisition layout.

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
- **USGS/NHDPlus**: the Allegheny 0501 daily window is 1990–2025. The
  observed arrival is the first finite daily discharge within that window.
  Many old stations are left-censored at 1990. The pre-1990 local files cover
  retired stations with zero overlap with the active-window station set.
  The summary records the resulting true-cohort inference limitation and
  identifies the matching FileGDB as a potential river-network source.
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
train-only masked scaler statistics and complete-window checks for each split.
It also verifies the USGS HUC8/HUC12 metadata and quality flag array.
It writes `reports/verification_report.json`
and, when the local HZMB wide CSV is available,
`reports/hzmb_alignment_report.md`.
