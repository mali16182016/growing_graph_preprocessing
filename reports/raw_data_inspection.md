# Raw Data Inspection Report

Generated: 2026-12-11T21:27:56.008754+08:00

This is a read-only Stage 01 inspection. No raw value, timestamp, mask, node set, or graph was modified.

## Executive summary

| Dataset | Time span | Nominal frequency | Nodes/series observed | Missingness signal | Prior information |
|---|---:|---:|---:|---|---|
| EvoXXLTraffic | 1999-07-01T00:00:00 to 2025-12-31T23:55:00 | 5 min (PeMS); 60 min (tfNSW) | annual PeMS entries: 213 | full-year x is filled; cache masks preserve availability | yearly adjacency + coordinates |
| London Smart Meters | 2011-11-23 09:00:00.0000000 to 2014-02-28 00:00:00.0000000 | 30 min | 5561 households | 5,560 missing/non-numeric rows | tariff attributes; no ACORN file found |
| UCI Electricity | 2011-01-01 00:15:00 to 2015-01-01 00:00:00 | 15 min | 370 clients | 0 NaN values; leading zeros encode arrival | none |
| USGS + NHDPlus | 1908-01-01 to 2025-12-31 | daily | 107 stations | absent dates are implicit gaps; qualifiers retained | directed river network + WBD |

## EvoXXLTraffic

- Files: 8,917; bytes: 201,243,944,700.
- Full-year catalog entries: 213 across 9 PeMS districts.
- Entry sensor counts: {'min': 6, 'median': 1266.0, 'max': 4900}.
- Coordinate files: 9; columns: district, year, column, sensor_id, lat, lon, lat_lon_source, dated_lat, dated_lon, dated_snapshot.
- Representative cache mask true fractions: {'observed': 0.6372808779302105, 'available': 0.8583321746384872, 'record_present': 0.9986559139784946, 'flow_reported': 0.6372808779302105}.
- Important: full_year/x has already been filled. A preprocessing implementation must use sensor first appearance and cache availability masks rather than infer missingness from NaN values.

## London Smart Meters

- Scan mode: full (168/168 CSV files).
- Rows scanned: 167,932,474; households: 5,561.
- Columns: ['LCLid', 'stdorToU', 'DateTime', 'KWH/hh (per half hour)'].
- Arrival-time quantiles: {'min': '2011-11-23 09:00:00.0000000', 'q25': '2012-04-11 10:30:00.0000000', 'median': '2012-05-15 08:30:00.0000000', 'q75': '2012-06-23 10:30:00.0000000', 'max': '2013-10-30 00:30:00.0000000'}.
- Valid rows per household: {'min': 44, 'median': 31107.0, 'max': 39751}.
- Tariff-group row counts: {'Std': 134148703, 'ToU': 33783771}.
- Missing/non-numeric KWH rows: 5,560 (0.003311%).
- ACORN household classification metadata is not present. The available static/temporal prior is tariff membership and the Tariffs.xlsx schedule.

## UCI Electricity

- Shape on disk: 140,256 timestamps x 370 clients.
- First-nonzero arrival index summary: {'min': 0, 'q25': 0, 'median': 35040, 'q75': 35040, 'max': 124224, 'distinct_count': 41}.
- All-zero clients: 0; zero fraction over finite values: 20.151071%.
- Missing values parsed as NaN: 0.
- No prior graph information is present; this dataset is suitable for a no-prior/dynamic-edge stress test.

## USGS and NHDPlus HR

- RDB files: 5; daily records: 802,472; unique sites: 107.
- Metadata series-begin quantiles: {'min': '1903-09-04', 'q25': '1937-10-01', 'median': '1951-10-01', 'q75': '1974-10-01', 'max': '2025-11-11'}.
- Local RDB observed-start quantiles: {'min': '1908-01-01', 'q25': '1962-10-01', 'median': '1990-01-01', 'q75': '1990-01-01', 'max': '2025-11-11'}.
- RDB series left-censored at 1990-01-01: 50.
- Valid records per site: {'min': 15, 'median': 6574.0, 'max': 22644}.
- Implicit daily gap rates: {'min': 0.0, 'median': 0.0, 'max': 0.5949209316818571, 'note': "Computed against each site's first-to-last inclusive daily calendar; absent days are not explicit RDB rows."}.
- Qualifier counts: {'A:e': 51345, 'A': 747442, 'A:R': 397, 'P': 2888, 'P:e': 399, 'A:>': 1}.
- NHDPlus catalog names confirmed: NHDFlowline, NHDPlusCatchment, NHDPlusEROMMA, NHDPlusFlow, PlusFlow, WBDHU12, WBDHU4, WBDHU8.
- Python FileGDB reader available: False. The active Python environment has no Fiona/GDAL/pyogrio reader. Stage 02 must use an available ArcPy environment or add a compatible geodatabase reader before extracting PlusFlow and flowline records.

## Implications for Stage 02

1. Node arrival must be derived per dataset using its real evidence: annual sensor first appearance and cache masks (Evo), first valid meter reading (London), first nonzero value (UCI), and first valid daily discharge (USGS).
2. London requires stratified sampling before pivoting because the long table is much larger than the target 150--300 nodes.
3. UCI must retain leading zeros as pre-arrival evidence while distinguishing them from post-arrival true zeros.
4. USGS RDB omits absent dates, so daily reindexing must create mask=0 gaps; qualifiers should remain available for quality filtering decisions. Metadata series begin and local-window arrival must remain distinct because the active-station RDB download is left-censored at 1990.
5. Evo full-year matrices are filled; missingness cannot be reconstructed from numeric values alone.
6. Split indices and train-only normalization will be designed only after candidate node subsets satisfy max(arrival_idx) < test_start with sufficient L and H.
7. NHDPlus topology extraction requires ArcPy or a compatible Fiona/GDAL/pyogrio environment; the active Python 3.12 environment currently has none of these readers.

## Bounded directory trees

### evoxxltraffic

```text
.gitattributes (2504 bytes)
caches/
  pems03/
    2001/
    2002/
    2003/
    2004/
    2005/
    2006/
    2007/
    2008/
    2009/
    2010/
    2011/
    2012/
    2013/
    2014/
    2015/
    2016/
    2017/
    2018/
    2019/
    2020/
    2021/
    2022/
    2023/
    2024/
    2025/
  pems04/
    2002/
    2003/
    2004/
    2005/
    2006/
    2007/
    2008/
    2009/
    2010/
    2011/
    2012/
    2013/
    2014/
    2015/
    2016/
    2017/
    2018/
    2019/
    2020/
    2021/
    2022/
    2023/
    2024/
    2025/
  pems05/
    2005/
    2006/
    2007/
    2008/
    2009/
    2010/
    2011/
    2012/
    2013/
    2014/
    2015/
    2016/
    2017/
    2018/
    2019/
    2020/
    2021/
    2022/
    2023/
    2024/
    2025/
  pems06/
    2005/
    2006/
    2007/
    2008/
    2009/
    2010/
    2011/
    2012/
    2013/
    2014/
    2015/
    2016/
    2017/
    2018/
    2019/
    2020/
    2021/
    2022/
    2023/
    2024/
    2025/
  pems07/
    2001/
    2002/
    2003/
    2004/
    2005/
    2006/
    2007/
    2008/
    2009/
    2010/
    2011/
    2012/
    2013/
    2014/
    2015/
    2016/
    2017/
    2018/
    2019/
    2020/
    2021/
    2022/
... truncated after 120 entries
```

### london_smart_meters

```text
metadata/
  CITATION_AND_LICENSE.md (640 bytes)
  official_dataset_page.html (87059 bytes)
raw/
  Partitioned LCL Data.zip (795722689 bytes)
  partitioned_csv/
    Small LCL Data/
  Tariffs.xlsx (245384 bytes)
```

### uci_electricity

```text
metadata/
  CITATION_AND_LICENSE.md (603 bytes)
  official_dataset_page.html (75023 bytes)
raw/
  electricityloaddiagrams20112014.zip (261335609 bytes)
  extracted/
    __MACOSX/
    LD2011_2014.txt (710998915 bytes)
  speedtest_gitlab.part (1032192 bytes)
  speedtest_old_endpoint.part (1023867 bytes)
```

### usgs_nhdplus

```text
hydrography/
  extracted/
    NHDPLUS_H_0501_HU4_GDB.gdb/
    NHDPLUS_H_0501_HU4_GDB.jpg (381712 bytes)
    NHDPLUS_H_0501_HU4_GDB.xml (19274 bytes)
  NHDPLUS_H_0501_HU4_GDB.zip (137787554 bytes)
  NHDPLUS_H_0501_HU4_GDB.zip.part (22626304 bytes)
metadata/
  candidate_surveys/
    sites_05010001.rdb (6433 bytes)
    sites_05010002.rdb (4879 bytes)
    sites_05010003.rdb (5835 bytes)
    sites_05010004.rdb (6583 bytes)
    sites_05010005.rdb (5502 bytes)
    sites_05010006.rdb (6863 bytes)
    sites_05010009.rdb (4705 bytes)
  collections.json (124464 bytes)
  daily_queryables.json (17920 bytes)
  monitoring_locations_queryables.json (13874 bytes)
  NHDPLUS_H_0501_HU4_GDB.xml (19274 bytes)
  nwis_daily_values_service_docs.html (20715 bytes)
  SOURCES_AND_USE_NOTES.md (966 bytes)
  streamflow_file_integrity_summary.csv (952 bytes)
  time_series_metadata_queryables.json (8104 bytes)
  upper_ohio_bbox_discharge_daily_series.geojson (142024 bytes)
  upper_ohio_daily_discharge_series_inventory.csv (21752 bytes)
  upper_ohio_probe.json (16426 bytes)
  upper_ohio_streamgages_all.geojson (1939594 bytes)
  usgs_water_ogc_api_docs.html (57292 bytes)
station_metadata/
  upper_ohio_0501_daily_discharge_series_inventory.csv (21752 bytes)
  upper_ohio_0501_selected_streamgages.geojson (239742 bytes)
streamflow/
  upper_ohio_0501_daily_discharge_1990_2025_batch_01.rdb (5940644 bytes)
  upper_ohio_0501_daily_discharge_1990_2025_batch_02.rdb (7110658 bytes)
  upper_ohio_0501_daily_discharge_1990_2025_batch_03.rdb (5464393 bytes)
  upper_ohio_0501_retired_pre1990_daily_discharge_batch_01.rdb (3714933 bytes)
  upper_ohio_0501_retired_pre1990_daily_discharge_batch_02.rdb (3332400 bytes)
```
