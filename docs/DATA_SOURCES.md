# Data sources

All data is real, public Indian government data (or a public weather API). Nothing is
synthetic except the small hand-written fixtures in `tests/`, which are labelled as such.
Every downloaded file is recorded in `data/raw/manifest.csv` (URL, timestamp, bytes, SHA-256).

| Key | Dataset | Publisher (original) | Access | Coverage | Raw location |
|---|---|---|---|---|---|
| `crop_apy` | Crop-wise Area, Production & Yield (district × crop × season) | Directorate of Economics & Statistics (DES), Ministry of Agriculture & Farmers Welfare — via [India Data Portal](https://ckandev.indiadataportal.com/dataset/area-production-yield-apy) | Automatic CSV download (56 MB) | 1997-98 → 2022-23, 740 districts | `data/raw/crop_apy/` |
| `imd_state_daily` | Daily state rainfall: actual, normal, % deviation | India Meteorological Department (IMD) — via [India Data Portal](https://ckandev.indiadataportal.com/dataset/climate-data) | Automatic CSV download (13 MB) | 2009-01-01 → 2024-01-18 | `data/raw/imd_state_daily/` |
| `imd_subdivision` | Sub-divisional monthly rainfall, 36 met. subdivisions | IMD — via [data.gov.in](https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017) | **Manual download** (form on data.gov.in) | 1901 → 2017 | `data/raw/imd_subdivision/*.csv` |
| `cpi_mospi` | CPI (base 2012) General index & YoY inflation by state × rural/urban/combined | Ministry of Statistics & PI (MoSPI) — [eSankhyiki API](https://api.mospi.gov.in) | Automatic, paged API (no key) | Jan 2011 → Dec 2025 | `data/raw/cpi_mospi/` |
| `open_meteo` | Daily precipitation, Tmax, Tmin at each state capital | [Open-Meteo](https://open-meteo.com) archive API (ERA5 reanalysis) | Automatic API (no key) | Rolling last ~120 days | `data/raw/open_meteo/` |

## Manual download (IMD sub-divisional rainfall)
1. Open https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017
2. Download → CSV, fill in the short purpose form (Non-commercial / Academic).
3. Save the CSV into `data/raw/imd_subdivision/` (any file name).
4. Re-run `make pipeline` (or `python -m pipelines.run_pipeline`).

## How the rainfall series is built (Option C)
| Years | Source | `source` value | Trust |
|---|---|---|---|
| 1901–2017 | IMD sub-divisional monthly rainfall → state = equal-weighted mean of member subdivisions | `imd_subdivision` | Primary, official |
| 2018–Jan 2024 | IMD daily state file × per-state ratio fitted on the 2009–2017 overlap (monsoon and non-monsoon months separately) | `imd_state_daily_calibrated` | `low_confidence = TRUE` if holdout MAPE > 15 % |
| (file missing) | IMD daily state file as-is | `imd_state_daily_uncalibrated` | Always `low_confidence = TRUE` |

- Normals for **all** years are the 1961–2010 mean of the subdivision series, so every
  departure is measured against the same baseline.
- Calibration is scored honestly: ratios are fitted on 2009–2014 and evaluated on 2015–2017
  monsoon totals (`clean.rain_calibration_validation`: MAPE before vs after calibration).
  Final ratios are then refit on 2009–2017.
- Equal subdivision weights are an approximation (subdivision areas are not in the data);
  e.g. West Rajasthan is larger than East Rajasthan but gets the same weight.

### Calibration results (run on real data, 2026-12-09)
- Holdout (2015–17) monsoon-total error, median across 34 states: **14.5 % uncalibrated → 8.1 % calibrated**.
  Biggest fixes: Karnataka 47.0 → 7.8 %, Maharashtra 25.7 → 4.4 %, Kerala 27.5 → 13.6 %, Meghalaya 82.1 → 22.9 %.
- **Calibration made some states worse**: Tamil Nadu 17.8 → 54.9 %, Jammu & Kashmir 19.1 → 68.0 %,
  Uttar Pradesh 5.1 → 11.0 %, Telangana 2.9 → 8.2 %. Tamil Nadu gets most rain from the
  north-east monsoon (Oct–Dec), so its June–Sept ratio is unstable. TN and J&K are flagged
  low-confidence; UP and Telangana stay under the 15 % bar and are *not* flagged.
- 12 states are `low_confidence` for 2018+: Delhi, Manipur, DNH & DD, Meghalaya, Nagaland, Mizoram,
  Goa, Chandigarh, Puducherry, Tamil Nadu, Ladakh, Jammu & Kashmir (204 of 930 post-2017 modelling rows).
- Check against IMD's published all-India departures (as recalled, not re-downloaded): weighting
  states by kharif crop area, 2019 = +12 % (IMD ≈ +10 %), 2009 = −22 % (≈ −22 %), 2015 = −15 % (≈ −14 %).
  An *unweighted* state mean looks biased negative only because many small northern/NE states count equally.
- **2020 has no monsoon value**: 51 % of July 2020 days are blank in the daily file, so July fails the
  80 % coverage rule for every state. Left missing rather than imputed.
- Andaman & Nicobar and Lakshadweep have no overlap to calibrate on; their post-2017 months are dropped.
- Parsing check: monthly sums reproduce the file's own JJAS column within 0.2 mm (rounding).

## Known source issues found during profiling
| Source | Issue | How it is handled |
|---|---|---|
| crop_apy | `Total` season rows equal the sum of the season rows | Dropped (`DROP_TOTAL_SEASON`) |
| crop_apy | Cotton/Jute/Mesta/Sannhamp production is in **bales** although labelled "Tonnes" (national cotton total ≈ 34M ≈ official ~36M bales, 2013-14) | Converted to tonnes (170 kg / 180 kg bales) |
| crop_apy | Missing production stored with yield = 0 | Yield set to NULL |
| crop_apy | **State-year unit slips** found in EDA: Haryana cotton 2020-21 production ≈ 1/1000, Gujarat cotton 2021-22 ≈ 1/100 of neighbouring years; Maharashtra cotton 1997-98 *area* ≈ 1/100 (district yields up to 108 t/ha) | `unit_suspect` flag (yield ≥ 10× from series median): 11 state-crop-years, excluded from modelling |
| crop_apy | Yields up to 1,494 t/ha for maize | NULL above 30 t/ha for field crops |
| crop_apy | Data is back-cast to current state/district boundaries (Telangana districts exist from 1997) | No re-mapping needed; LGD district codes are stable (0 code→name conflicts) |
| crop_apy | National rice/wheat totals in recent years are above the figures I recall from *Agricultural Statistics at a Glance* (Punjab wheat matches; e.g. Madhya Pradesh wheat roughly doubles 2017→2019). Not verified against the official publication. | Kept as published; `analytics.national_crop_totals` exists for reconciliation in EDA |
| imd_state_daily | Source "% deviation" reaches 362,300% where the daily normal is ~0 | Dropped; recomputed from monthly totals |
| imd_state_daily | **Actual rainfall is not on the same footing as the normal for several states** (2009-23 mean actual/normal: Meghalaya 0.38, Kerala 0.73, DNH 3.75). Kerala 2018 (flood year) shows −15% | **Option C** (below): used only after 2017, calibrated to the subdivision series |
| imd_state_daily | 29 exact duplicate state-days (2023-04-30); 2020 has extra gaps | Duplicates dropped; months < 80 % observed set NULL |
| cpi_mospi | Jan–May 2013 published twice with different index values | Kept the version consistent with index(t+12)/(1+inflation(t+12)) |
| cpi_mospi | One index = 0.0 | Set NULL |
| all | DNH and Daman & Diu merged into one UT in 2020 | Older separate series averaged into the merged UT (unweighted) |
