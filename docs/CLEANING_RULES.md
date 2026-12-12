# Cleaning rules

Every rule below writes a row to `logs/cleaning_log.csv` each run (run id, dataset,
rule id, action, description, rows affected). Thresholds live in `config/settings.yaml`.

## Name standardisation (`pipelines/cleaning/names.py`)
1. Build a match key: lower-case, `&` → `and`, punctuation removed, whitespace collapsed.
2. Look the key up in the curated alias tables:
   - `pipelines/mappings/state_aliases.csv` (renames like Orissa → Odisha, UT merger, typos)
   - `pipelines/mappings/subdivision_aliases.csv` (e.g. the IMD file's `MATATHWADA` typo)
3. Otherwise match against the canonical list (`states.csv`, `subdivision_to_state.csv`).
4. Unmatched names are dropped and logged (`*_NAME_UNMAPPED`).

Every raw → canonical pairing actually seen is stored in `clean.name_mapping_audit`.
District names come only from the crop file and are keyed by LGD district code,
which maps 1:1 to a name in all years (`DISTRICT_CODE_NAME_1TO1` check), so no
district alias table is needed yet. One will be added if a later source joins on district names.

## Crop production
| Rule id | Action | Why |
|---|---|---|
| DROP_TOTAL_SEASON | drop | `Total` rows duplicate the season rows |
| TYPE_CROP_YEAR | derive | `1997-1998` → 1997; kharif of agri-year 1997-98 grows in the 1997 monsoon |
| BALES_TO_TONNES | convert | Fibre crops reported in bales |
| NULL_PRODUCTION_YIELD | set NULL | Missing production ≠ zero yield |
| TINY_AREA | set NULL | Yield on < 1 ha is noise |
| FLAG_ZERO_PRODUCTION | flag + exclude from yield | Can't tell crop failure from non-reporting |
| IMPOSSIBLE_YIELD | set NULL | > 30 t/ha for field crops |
| FLAG_YIELD_OUTLIER | flag (kept) | Robust z (median/MAD) > 3.5 within crop × state; investigated in EDA |
| `unit_suspect` (analytics, SQL) | flag, exclude from modelling | State-crop-year yield ≥ 10× away from its series median — unit slips, not weather (added in Phase 2 after EDA found Haryana cotton 2020-21 ≈ 1/1000 of normal) |

## Rainfall
| Rule id | Action | Why |
|---|---|---|
| DROP_EXACT_DUPLICATES | drop | Duplicate state-days |
| DROP_SOURCE_DEVIATION | drop column | Daily % deviation explodes near zero normals |
| MERGE_UT_SERIES | average | DNH + Daman & Diu merged in 2020 |
| MONTH_LOW_COVERAGE | set NULL | < 80 % of days observed |
| MONTH_SCALE_MISSING_DAYS | impute | 80–99 % observed → scale total to full month |
| RESHAPE_WIDE_TO_LONG | reshape | Subdivision file JAN..DEC → rows |
| RANGE_* | set NULL | Negative or physically impossible values |
| SUBDIV_TO_STATE_EQUAL_WEIGHT | derive | State = mean of member subdivisions (Option C) |
| SUBDIV_STATE_INCOMPLETE | set NULL | A member subdivision is missing that month |
| FIT_CALIBRATION_RATIOS | derive | Per-state ratio daily → subdivision, fitted 2009-14, scored 2015-17 |
| FLAG_LOW_CONFIDENCE_CALIBRATION | flag | Holdout monsoon MAPE > 15 % or too little overlap |
| STITCH_CALIBRATED_YEARS | derive | 2018+ = daily × ratio, subdivision normals |
| NO_CALIBRATION_RATIO | drop | State absent from the overlap (cannot be calibrated) |
| STITCH_UNCALIBRATED | flag | Subdivision file missing: everything low-confidence |

## CPI
| Rule id | Action | Why |
|---|---|---|
| RESOLVE_DUPLICATE_VERSIONS | drop | Two published versions for Jan–May 2013 |
| MERGE_UT_SERIES | average | UT merger (unweighted approximation) |
| RANGE_CPI_INDEX / RANGE_CPI_INFLATION | set NULL | e.g. index = 0.0 |
| RECOMPUTE_YOY_INFLATION | impute | index(t) / index(t−12) − 1 when the source leaves it blank |
| FLAG_PROVISIONAL | flag | Status `F*` |
