# USGS basin eligibility audit

Daily modeling window 1990-01-01 to 2025-12-31. The common screen requires 365 valid training and pre-test days, at least 80% test coverage, nonconstant training data, and observations through the final month.

| Basin | Files | Inventory stations | Observed stations | Eligible | Arrivals at grid start | Early / mid / late | Station minimum met |
|---|---:|---:|---:|---:|---:|---|---|
| Allegheny 0501 | 5 | 107 | 107 | 49 | 45 | 45 / 2 / 2 | Yes |
| Upper Ohio 0503 | 38 | 145 | 142 | 42 | 30 | 30 / 5 / 7 | No |

Minimum eligible stations **45**. Primary arrival-cohort inference requires at least 15 stations in each true cohort.

- Allegheny 0501 falls below the true-cohort minimum.
- The 0501 FileGDB catalog contains NHDFlowline and NHDPlusFlow. A station-level graph requires a station-to-flowline crosswalk.
- Upper Ohio 0503 falls below the true-cohort minimum.
- The 0503 FileGDB catalog contains NHDFlowline and NHDPlusFlow. A station-level graph requires a station-to-flowline crosswalk.

The `usgs_nhdplus` benchmark uses Allegheny 0501 and a spatial HUC8 prior. Upper Ohio 0503 is assessed at raw-data screening stage.

[USGS NHDPlus HR user guide](https://pubs.usgs.gov/publication/sir20255031)
