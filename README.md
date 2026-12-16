# Growing-graph preprocessing

This project converts HZMB and four external datasets to a shared input contract
for multivariate forecasting on growing graphs. The forecasting project reads
the published datasets from `processed/`.

## Setup

Run the commands below from this repository. Use Python 3.11 or later and install
the core dependencies in your environment.

```powershell
python -m pip install -r .\configs\requirements.txt
```

The default raw-data directory is `E:\Projects_Python\immersed_tunnel\datasets`.
The preprocessors accept `--datasets-root`, `--output-root`, and `--config`.
Dataset settings are in [configs/preprocessing.json](configs/preprocessing.json).
Direct USGS FileGDB extraction requires pyogrio, GeoPandas and Shapely 2. The USGS
examples use the local `subsidence` Conda environment.

## Main workflow

### Inspect raw inputs

Run this for a first acquisition or after raw inputs change. It reads the raw
files and writes `reports/raw_data_inspection.md` and
`reports/raw_data_inspection.json`. Pass `--reuse-london-scan` if the existing
report already contains a complete scan of the same London files.

```powershell
python inspect_raw_data.py
```

### Audit downloaded datasets

Run the audit before preprocessing a new acquisition or when the raw inputs
change. The quick audit covers the file inventory and the evidence for
forecasting and graph learning.

```powershell
python -m preprocessing_support.run_data_audit --mode quick
python -m preprocessing_support.run_data_audit --mode detailed --dataset usgs_nhdplus
```

The audit uses [configs/data_audit.json](configs/data_audit.json) by default.
`--stage inventory` inspects files and metadata. `--stage readiness` evaluates
forecasting and graph-learning suitability. The default `--stage all` runs
both. Repeat `--dataset` to select multiple datasets. `usgs_nhdplus` selects both
USGS basins. `--inventory-file` reuses a compatible inventory, while
`--refresh-inventory` requests a fresh scan. `--checksums` adds file hashing.

Quick and detailed audits write to `results/data_audit/quick/` and
`results/data_audit/detailed/` respectively. A rerun overwrites the reports for
the requested stage. Use `--output-dir` to keep a separate named audit or
`--no-overwrite` to protect existing reports. The inventory and readiness
subdirectories contain Markdown, CSV and JSON evidence, and `run_manifest.json`
records the latest invocation and its output hashes.

### Build the datasets

Run the affected preprocessors when inputs, settings or processing logic
change. Run all five for a complete build. These commands write directly to
the matching dataset directories in `processed/` and update the existing
output files.

**Only the user may run commands that write to `processed/`.** Before
rebuilding a published dataset, archive the dataset files being replaced
under `processed_rebuild/` if the previous version needs to be recoverable.
Keep the verified datasets that are unaffected by the rebuild in `processed/`.

```powershell
python preprocess_evoxxltraffic.py
python preprocess_london_smart_meters.py
python preprocess_uci_electricity.py
conda run --no-capture-output -n subsidence python preprocess_usgs_nhdplus.py
python preprocess_hzmb.py
```

`processed_rebuild/` holds archived releases and optional reusable exports.
The build commands above use `processed/` as their output location.

### Verify and freeze a release

Verify the five datasets in `processed/` before sealing the release. The
verification command reads the data and refreshes
`reports/verification_report.json` and `reports/hzmb_alignment_report.md`.

```powershell
python verify_processed.py --processed-root .\processed --report-dir .\reports
```

Once verification passes, the user can seal the release. Freezing rechecks all
five datasets and writes a read-only `MANIFEST.json` with split definitions,
verification status and SHA-256 hashes. On a rerun, it archives the previous
manifest as `processed_rebuild/MANIFEST_<UTC timestamp>.json` before publishing
the replacement. If validation fails, the existing manifest stays in place.

```powershell
python freeze_processed.py --processed-root .\processed
```

## Optional diagnostics and graph tools

Run the executable tools in `preprocessing_support/` with `python -m` from the
repository root. The remaining modules, including `utils.py`,
`hzmb_design_prior.py`, `usgs_observations.py`, `usgs_raw_paths.py` and
`data_audit/`, are imported by the entry points.

### Dataset diagnostics and river graph export

```powershell
python -m preprocessing_support.inspect_evoxxltraffic_caches
python -m preprocessing_support.audit_usgs_basins
```

The Evo command prints PEMS03 cache coverage and mask evidence to the terminal.
The USGS command writes `reports/usgs_basin_audit.md` and
`reports/usgs_basin_audit.json`. Run it when the acquisitions or station
eligibility rules change.

The USGS preprocessor normally extracts the river graph itself. Use the
following workflow when GIS extraction and dataset preprocessing run in separate
environments. Both commands must use the same dataset settings and station
selection flags. The second command writes USGS data to `processed/` and is
run by the user.

```powershell
conda run --no-capture-output -n subsidence python -m preprocessing_support.extract_usgs_river_graph --output-dir .\processed_rebuild\usgs_river_export
python preprocess_usgs_nhdplus.py --river-graph-dir .\processed_rebuild\usgs_river_export
```

The export contains `station_reach_matches.csv`, `river_edges.csv` and
`river_graph_metadata.json`.

## Dataset contract

| File | Contents |
|---|---|
| `values.npy`, `mask.npy` | Time-by-node arrays containing raw `float32` values and a binary observation mask. Missing and pre-arrival values use zero storage fill. |
| `timestamps.npy`, `node_meta.csv` | Regular time grid and per-node arrival index, valid history length and group labels. `arrival_group` preserves tied arrival times. `history_group` balances nodes by valid history for evaluation. |
| `scaler.npz` | Per-node normalization fitted only to valid observations in the training split. |
| `prior_adj.npz` | Sparse prior graph when available. |
| `dataset_summary.json` | Grid, dimensions, lookback, horizon, chronological splits and data provenance. Use `splits.val_start` when present. Otherwise validation starts at `train_end`. |

| Dataset | Processing and prior |
|---|---|
| EvoXXLTraffic | Hourly PEMS03 data with dated spatial priors. The official full-year data are prefilled and lack a raw observation mask. Validation and test use one-lookback split isolation. |
| London Smart Meters | Hourly sums of complete half-hour pairs. Static tariff features and a sparse graph based on training-only load statistics and tariff. |
| UCI Electricity | Hourly means from complete 15-minute groups. First nonzero reading marks arrival. No prior graph is supplied. |
| USGS/NHDPlus | Daily discharge from Allegheny 0501 and Upper Ohio 0503. The HR graph stores weights at `A[downstream, upstream]`. The coordinate-based comparison graph is `prior_spatial_knn.npz`. Older stations are left-censored at the start of the window. |
| HZMB | Daily settlement data with three design-based relations for joints, within-element links and shared foundation regime. Static features encode foundation regime, alignment and estimated chainage. |
