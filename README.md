# Monsoon & Crop Yield Intelligence Platform (India)

> Work in progress — Phase 1 (ingestion, cleaning, warehouse, data quality) is built.
> The full README (architecture diagram, results, screenshots) is completed in later phases.

## Problem
How much does the south-west monsoon explain year-to-year variation in kharif crop yields
across Indian states, and can we forecast yield from rainfall patterns?

## Phase 1 architecture
```mermaid
flowchart LR
  A[DES crop APY CSV] --> R[(DuckDB raw)]
  B[IMD daily state rain CSV] --> R
  C[IMD subdivision CSV - manual] --> R
  D[MoSPI CPI API] --> R
  E[Open-Meteo API] --> R
  R --> P[pandas cleaning rules + cleaning_log.csv]
  P --> CL[(DuckDB clean)]
  CL --> S[sql/03_analytics.sql]
  S --> AN[(DuckDB analytics)]
  AN --> Q[data-quality checks]
```

## Run Phase 1
```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[dev]"   # Windows path shown
.venv/Scripts/python -m ingestion.run_ingestion      # downloads into data/raw
.venv/Scripts/python -m pipelines.run_pipeline       # builds data/warehouse.duckdb + checks
.venv/Scripts/python -m pytest -q
```
Outputs: `data/warehouse.duckdb` (schemas `raw`, `clean`, `analytics`, `quality`),
`logs/cleaning_log.csv`, `logs/data_quality_report.csv`, `logs/pipeline.log`.

### Phase 1 results
- Warehouse: 455k raw crop rows → 407k clean; 4,630 state × kharif-crop × year rows (1997–2022) joined to monsoon rainfall.
- Rainfall 1901–2017 from IMD subdivisions; 2018–2023 from the IMD daily file calibrated per state
  (holdout error 14.5 % → 8.1 % median; 12 states flagged low-confidence). 2020 is missing in the source.
- 39 cleaning rules logged per run; 25/25 data-quality checks pass; 28 unit tests pass.

### Phase 2 — EDA ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), charts in [docs/figures](docs/figures))
- Monsoon 1901–2017: 11 subdivisions show a significant decline (Gangetic plain, central India, NE, Kerala), 6 a rise (west, peninsula).
- Detrended kharif yield vs monsoon departure: positive for all 8 crops but modest (Spearman ρ 0.09–0.34); deficient
  monsoons cut cotton and groundnut yields by ~13–15% vs trend. Sensitivity is strongest in rainfed western/peninsular
  states, weak in irrigated Punjab/Haryana and high-rainfall eastern states.
- No detectable link between monsoon departure and rural (headline) CPI inflation.
- 11 state-crop-years with unit slips found and flagged `unit_suspect`.

![Yield response by rainfall bin](docs/figures/yield_response_bins.png)

### Phase 3 — forecasting models (`make phase3`, details in [docs/MODELING.md](docs/MODELING.md))
Task: forecast each state × kharif-crop yield at the end of the monsoon, using that year's rainfall and only
earlier yields. Expanding-window backtest over 2015–2022 (2020 untestable: no rainfall data), 755 state-crop-years.

| Model | MAE (t/ha) | RMSE | MAPE % | Median APE % | Area-weighted % | ΔMAPE vs trend (95% CI) |
|---|---|---|---|---|---|---|
| Naive: last year's yield | 0.246 | 0.411 | 19.4 | 9.2 | 14.5 | −0.9 [−2.3, +0.4] |
| Naive: causal trend | 0.262 | 0.398 | 20.3 | 10.6 | 13.9 | — |
| Ridge regression | 0.258 | 0.364 | 19.6 | 11.3 | 13.1 | −0.7 [−1.8, +0.4] |
| **Random forest** | **0.229** | **0.340** | **18.5** | 9.8 | **11.8** | **−1.9 [−3.0, −0.7]** |
| XGBoost | 0.238 | 0.352 | 19.0 | 10.2 | 12.7 | −1.3 [−2.4, −0.1] |
| ARIMA (per series) | 0.244 | 0.373 | 19.8 | 10.1 | 12.7 | −0.5 [−1.9, +0.9] |
| ARIMAX (+ monsoon) | 0.253 | 0.386 | 20.4 | 10.8 | 12.3 | +0.1 [−1.2, +1.5] |

Honest reading: random forest beats both naive baselines, but only modestly and it is **not** significantly better
than "last year's yield" (−1.0 pp, CI [−2.5, +0.5]). **Rainfall features add no significant skill**: the same
random forest without any rain input scores 18.8 % (Δ −0.3 pp, CI [−0.9, +0.3]); the gain comes from combining
yield-history signals. K-Means splits states into a rice/maize mono-crop group and a dryland cotton/oilseed/pulse belt
(k = 2, silhouette 0.31 — weak-to-moderate structure).

![Forecast error by model](docs/figures/phase3_model_mape.png)

### Phase 4 — LSTM, genetic algorithm, fuzzy logic (`make phase4`, details in [docs/MODELING.md](docs/MODELING.md#phase-4--lstm-genetic-algorithm-tuning-fuzzy-drought-risk))
- **Tuning XGBoost, 200 evaluations each on 2011–2014:** hand-written GA best validation MAPE 16.10 % (reached
  within 0.1 pp of the best in 69 evaluations), random search 16.14 % (114), grid search 16.22 % (never).
  Tuning cuts test MAPE from 19.0 % to 18.2 % (Δ −0.8 pp, CI [−1.3, −0.3]); GA vs random search is a tie.
- **PyTorch LSTM** (same folds, target and rows): 18.7 % MAPE — beats the naive baselines, does not beat random
  forest or tuned XGBoost (~18.2–18.5 %). Too little data for a sequence model to add skill.
- **Fuzzy drought risk score** (hand-written, 14 rules): "severe" band has a 61 % yield-loss rate vs 22 % for "low",
  but AUC 0.57 equals raw rainfall departure (0.58) — interpretable, not more accurate.

![Phase 4 model comparison](docs/figures/phase4_model_comparison.png)

### Phase 5 — "ask your data" text-to-SQL (`make ask Q="..."`, details in [docs/TEXT2SQL.md](docs/TEXT2SQL.md))
Question → the LLM (Claude or Gemini, set by `LLM_PROVIDER`) writes one DuckDB query → **validator** (sqlglot parse: one read-only SELECT, 9 allow-listed
tables, no file / network / settings functions) → run on a **read-only, external-access-off, config-locked**
connection with a row cap and timeout → the LLM summarises the rows. The SQL that ran is always shown.
- 43 security and pipeline tests (no network, synthetic test DB): 28 unsafe or invalid queries rejected (DROP, `; DELETE`, `read_csv('.env')`,
  `getenv('LLM_API_KEY')`, ATTACH, COPY, PRAGMA, `SELECT INTO`, catalog tables, …); a simulated successful prompt
  injection that makes the model emit `DROP TABLE` changes nothing.
- Evaluation on 12 reference questions + 3 must-refuse questions (`make eval-sql`), run on `gemini-3.5-flash-lite`:
  **12/12 correct, 3/3 refused, warehouse unchanged**. It is a small hand-written set, so read it as "no failures
  found" rather than an accuracy rate ([details and caveats](docs/TEXT2SQL.md#evaluation-python--m-text2sqlevaluate)).

### Phase 6 — API + dashboard (`docker compose up`, details in [docs/SERVING.md](docs/SERVING.md))
```mermaid
flowchart LR
    subgraph Offline["Offline (make phase1 / phase3 / phase4)"]
        SRC[IMD · data.gov.in · MoSPI · Open-Meteo] --> ING[ingestion] --> WH[(DuckDB warehouse)]
        WH --> FE[features + models] --> ART[[model artifacts]]
        FE --> WH
    end
    subgraph Serving["docker compose up"]
        API[FastAPI :8000] -->|read-only| WH
        API --> ART
        API -->|/ask| T2S[text-to-SQL + validator] -->|read-only, locked| WH
        T2S <--> LLM[(Claude API)]
        DASH[Streamlit :8501] -->|HTTP only| API
    end
```
- **Endpoints:** `POST /predict/yield` (forecast or rainfall what-if), `GET /drought-risk`, `POST /drought-risk/scenario`,
  `GET /clusters/{state}`, `POST /ask`, plus dashboard data routes. OpenAPI docs at `/docs`.
- **Dashboard tabs:** KPIs · rainfall departures · drought risk + what-if sliders · model comparison · yield
  prediction · ask-your-data (SQL always shown).
- Forecasts rebuild features with the same causal rules as training (verified: Punjab rice 2019 trend 4.223 t/ha
  in both). In-sample years are labelled as such; every forecast carries the crop's out-of-sample backtest MAPE.

### Phase 7 — weekly refresh, monitoring, CI (`make refresh`, details in [docs/MONITORING.md](docs/MONITORING.md))
- **Refresh:** re-downloads changing sources (a failed download keeps the old file), backs up the warehouse,
  rebuilds with data-quality checks (rollback on failure), retrains only when a new crop year or monsoon season
  arrives, then logs next-season forecasts *before* actuals exist so live error can be measured honestly later.
- **Monitoring:**
  - **Freshness** of every source and the **data-quality** results.
  - **Drift:**
    - history features: PSI and KS test against the last 10 training years
    - rainfall features: how unusual the season is among the training seasons (row-level PSI is misleading when every row shares one monsoon)
    - states or crops the model hasn't seen
  - **Performance:** error per backtest year compared with the naive forecast, and live error once actuals are published.
- **First real run (2026-12-11):** 6.3 min, no retrain needed, 117 forecasts logged. Status **ALERT** for real reasons:
  - The IMD daily rainfall source stops at Jan 2024 and the base-2012 CPI series at Dec 2025.
  - **August 2023 rainfall (−43 % across states) lies outside the whole training range (−27 % to +14 %)**, so
    2023-24 forecasts are extrapolations.
- **CI:** ruff + 141 pytest tests; Docker job validates compose, builds the image and imports every serving module.

See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) and [docs/CLEANING_RULES.md](docs/CLEANING_RULES.md).
