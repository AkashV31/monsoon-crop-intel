# Monsoon & Crop Yield Intelligence Platform (India)

[![CI](https://github.com/AkashV31/monsoon-crop-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/AkashV31/monsoon-crop-intel/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![DuckDB](https://img.shields.io/badge/warehouse-DuckDB-yellow)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An end-to-end data platform that measures how much India's south-west monsoon drives kharif crop yields and forecasts
next season's state-level yields from rainfall and yield history. It covers the full lifecycle: ingestion from public
government sources, a tested DuckDB warehouse, statistical and machine-learning models with honest backtests, a FastAPI
service, a Streamlit dashboard, a guarded natural-language-to-SQL interface, and a weekly refresh with drift monitoring.

All data is real and public (IMD, Ministry of Agriculture, MoSPI, Open-Meteo). Only the small test fixtures in `tests/`
are synthetic, and they are labelled as such.

![Dashboard](docs/figures/dashboard.png)

## Contents
- [Key results](#key-results)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Dashboard](#dashboard)
- [Using the API](#using-the-api)
- [Project structure](#project-structure)
- [How it works](#how-it-works)
- [Testing and CI](#testing-and-ci)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)

## Key results

| Area | Result |
|---|---|
| Data | 407K district crop records, 197K daily and 53K monthly rainfall rows (1901–2023), 19K CPI rows; 25 automated data-quality checks, all passing |
| Forecasting | GA-tuned XGBoost: **18.2 % MAPE** on an 8-year out-of-sample backtest (755 state-crop-years), vs 20.3 % for a trend baseline |
| Honest finding | Monsoon rainfall adds **no significant skill** at state level once yield history is used (ablation Δ −0.3 pp, 95 % CI [−0.9, +0.3]) |
| Optimisation | Hand-written genetic algorithm reached near-best XGBoost settings in 69 evaluations vs 114 for random search (same 200-evaluation budget) |
| Drought risk | 14-rule fuzzy model: "severe" band had a 61 % yield-loss rate vs 22 % for "low" |
| Text-to-SQL | 12/12 reference questions answered and 3/3 unsafe requests refused (Gemini 3.5 Flash-Lite), warehouse unchanged; 28 attack queries blocked in tests |
| Monitoring | First live run flagged August 2023 rainfall (−43 %) as outside the entire training range |

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Public sources"]
        IMD[IMD rainfall]
        DES[DES crop statistics]
        CPI[MoSPI CPI API]
        OM[Open-Meteo API]
    end
    subgraph Offline["Batch pipeline"]
        ING[ingestion<br/>retries + provenance] --> RAW[(DuckDB raw)]
        RAW --> CLEAN[cleaning rules<br/>+ cleaning log] --> CL[(clean)]
        CL --> SQL[analytics SQL] --> AN[(analytics)]
        AN --> DQ[data-quality checks]
        AN --> ML[features + models<br/>backtest, GA tuning] --> ART[[model artifacts]]
    end
    subgraph Serving["docker compose up"]
        API[FastAPI :8000] -->|read-only| AN
        API --> ART
        API -->|/ask| T2S[text-to-SQL<br/>validator + locked connection] --> AN
        T2S <--> LLM[(Claude or Gemini)]
        DASH[Streamlit :8501] -->|HTTP| API
    end
    subgraph Ops["Weekly"]
        REF[refresh: download, rebuild,<br/>rollback, retrain if needed] --> MON[monitoring: freshness,<br/>quality, drift, live error]
    end
    Sources --> ING
    REF --> ING
```

## Tech stack

| Layer | Tools |
|---|---|
| Data | Python 3.11, pandas, DuckDB, requests |
| Modelling | scikit-learn, XGBoost, statsmodels (ARIMA/ARIMAX), PyTorch (LSTM), NumPy |
| Methods | Expanding-window backtest, bootstrap confidence intervals, genetic algorithm, fuzzy inference, K-Means |
| LLM | Anthropic SDK (Claude) or Google GenAI SDK (Gemini), sqlglot for SQL validation |
| Serving | FastAPI, Uvicorn, Streamlit, Altair |
| Ops | Docker Compose, GitHub Actions, pytest, ruff |

## Quick start

**Prerequisites:** Python 3.11, and Docker Desktop for the containerised option.

```bash
git clone https://github.com/AkashV31/monsoon-crop-intel.git
cd monsoon-crop-intel
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,app]"      # macOS/Linux: .venv/bin/python
cp .env.example .env                                     # optional: add an LLM key for /ask
```

**1. Build the data and models** (raw data and models are not committed):

```bash
make phase1      # download sources and build data/warehouse.duckdb (~5 min)
make phase3      # features, baselines, ML models, clustering (~5 min)
make phase4      # GA tuning, LSTM, fuzzy drought risk (needs PyTorch: pip install -e ".[dl]")
```

One source (IMD sub-divisional rainfall, 1901–2017) needs a short manual download from data.gov.in;
see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md#manual-download-imd-sub-divisional-rainfall).

**2. Run the API and dashboard**

On Windows, double-click **`run.bat`**. It starts both, picks free ports and opens the browser. No internet or Docker is
needed; only "Ask the data" calls an online model. [How the app runs](docs/HOW_TO_RUN.md#how-the-app-runs) explains each step.

With Docker:

```bash
docker compose up -d --build     # API on http://localhost:8000/docs, dashboard on http://localhost:8501
```

Or by hand: `make api` and, in a second terminal, `make dashboard`.

**3. Optional: ask questions in plain English.** Set `LLM_PROVIDER` (`anthropic` or `google`) and `LLM_API_KEY` in
`.env`, then:

```bash
make ask Q="Which 5 states had the largest monsoon deficit in 2023?"
```

On Windows without `make`, every target maps to one command listed in the [Makefile](Makefile) and
[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md).

## Dashboard

Six pages, each with its own address. Brown always means dry, blue wet and green crop yield, in both light and dark mode.

| Page | What it answers |
|---|---|
| Monsoon | Where did it rain in any year since 1901, and how does each state compare with normal? |
| Drought risk | Which states were at risk, and what would a different monsoon have meant? |
| Yield forecast | What yield is expected for a state and crop, with its typical error and a rainfall what-if? |
| Model accuracy | How far off was each model, next to the naive baselines? |
| Ask the data | A question in plain English, answered with the SQL that ran |
| System health | Is the data current, and can the forecasts still be trusted? |

The dashboard only talks to the API, never to the database.

## Using the API

Interactive documentation is served at `http://localhost:8000/docs`. The main endpoints:

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/predict/yield` | Forecast one state-crop-season, optionally with a rainfall what-if |
| `GET` | `/drought-risk` | Fuzzy drought-risk scores by state and year |
| `POST` | `/drought-risk/scenario` | Drought risk for a hypothetical monsoon |
| `GET` | `/clusters/{state}` | States with a similar crop and rainfall profile |
| `POST` | `/ask` | Natural-language question → validated SQL → answer (SQL always returned) |
| `GET` | `/monitoring/summary` | Latest freshness, quality, drift and performance status |

```bash
curl -X POST localhost:8000/predict/yield -H "content-type: application/json" \
     -d '{"state": "Punjab", "crop": "Rice", "crop_year": 2023}'
```

Response (abridged):

```json
{"state": "Punjab", "crop": "Rice", "crop_year": 2023, "predicted_yield_t_ha": 4.521,
 "trend_yield_t_ha": 4.457, "monsoon_dep_pct": -11.0, "rain_source": "observed",
 "model": "XGBoost (GA-tuned)", "backtest_mape_pct": 8.8, "in_training_data": false}
```

Every forecast carries the crop's out-of-sample error, so a number is never shown without its uncertainty.

## Project structure

```
├── ingestion/        Downloaders for each source (retries, atomic writes, SHA-256 provenance manifest)
├── pipelines/        Cleaning rules, warehouse build, data-quality checks, feature engineering, weekly refresh
├── sql/              Raw-layer DDL and analytics-layer SQL
├── models/           Baselines, ML models, ARIMA, LSTM, genetic-algorithm tuning, fuzzy drought model, clustering
├── text2sql/         LLM providers, SQL validator, ask-your-data service, evaluation set
├── app/              FastAPI service, shared service layer, Streamlit dashboard (pages, charts and theme in app/ui)
├── monitoring/       Drift statistics, performance tracking, monitoring report
├── scripts/          Local start script behind run.bat, weekly refresh schedule
├── common/           Settings loader, logging, chart style
├── config/           settings.yaml (all non-secret configuration)
├── notebooks/        Exploratory data analysis
├── tests/            pytest suite (synthetic fixtures; no network)
├── docs/             Documentation, figures and recorded results
├── run.bat           Starts the app on Windows, also offline
├── Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## How it works

**Data engineering.** Five sources are ingested with retries and a provenance manifest, then cleaned by 33 logged
rules (name harmonisation, unit-slip detection, season mapping) into a layered DuckDB warehouse
(`raw → clean → analytics`). Rainfall from 1901–2017 comes from official IMD subdivision data. Rainfall from 2018–2023 is
built from the IMD daily file, calibrated per state against the overlap years (holdout error falls from 14.5 % to 8.1 %)
and flagged low-confidence where calibration is weak. Details: [DATA_SOURCES](docs/DATA_SOURCES.md),
[CLEANING_RULES](docs/CLEANING_RULES.md).

**Exploratory analysis.** Detrended yields respond to the monsoon monotonically and most steeply in deficits
(−9.4 % median yield below a −40 % monsoon), but correlations are modest (ρ 0.09–0.34) and irrigated states barely
respond. See [EDA](docs/EDA.md).

**Forecasting.** Each state-crop yield is forecast at the end of the monsoon from that season's rainfall and earlier
yields only, scored on an expanding-window backtest over 2015–2022 with bootstrap confidence intervals.

| Model | MAPE % | Δ vs trend baseline (95 % CI) |
|---|---|---|
| Naive: causal trend | 20.3 | — |
| Naive: last year's yield | 19.4 | −0.9 [−2.3, +0.4] |
| ARIMA (per series) | 19.8 | −0.5 [−1.9, +0.9] |
| PyTorch LSTM (5-seed ensemble) | 18.7 | — |
| Random forest | 18.5 | −1.9 [−3.0, −0.7] |
| **XGBoost, GA-tuned (served)** | **18.2** | — |

Random forest beats the trend baseline significantly, but no model is significantly better than simply repeating last
year's yield (served model: −1.2 pp, 95 % CI [−2.7, +0.4]). Rainfall features add no significant skill at state level.
The weather signal is real in the EDA but small next to yield history. Details: [MODELING](docs/MODELING.md).

**Ask your data.** The LLM writes one DuckDB query, which must pass a sqlglot validator (single read-only `SELECT`,
9 allow-listed tables, no file, network or settings functions). It then runs on a read-only, external-access-off
connection with a row cap and timeout. Even a successful prompt injection cannot modify data. Details:
[TEXT2SQL](docs/TEXT2SQL.md).

**Operations.** A weekly refresh re-downloads changing sources, backs up the warehouse, rebuilds with quality checks
(rolling back on failure), retrains only when a new season arrives, and logs next-season forecasts *before* actuals
exist so live error is measured honestly. Monitoring covers freshness, data quality, drift (PSI/KS plus a season-level
anomaly test) and live error. Details: [MONITORING](docs/MONITORING.md), [SERVING](docs/SERVING.md).

## Testing and CI

```bash
make test     # full test suite
make lint     # ruff, including required docstrings on public functions
```

GitHub Actions runs lint and tests on every push, then validates the Compose file and builds the Docker image. Tests
use small synthetic fixtures and mocked LLM responses, so they need no network or API key. The API tests also need the built
warehouse, so CI skips them: run the full suite locally before pushing.

## Limitations

- Forecasts are state-level kharif yields with typical errors of 9–35 % depending on the crop (cotton is worst).
- There is no irrigation variable, which is the main confounder of the rain–yield relationship.
- IMD daily rainfall ends in January 2024 and the base-2012 CPI series in December 2025, so monitoring reports the
  data as stale. 2023 rainfall lies partly outside the training range, so 2023-24 forecasts are extrapolations.
- The text-to-SQL evaluation set is small (15 cases): read 100 % as "no failures found", not as an accuracy estimate.
- The API has no authentication or rate limiting. It is intended for local and demo use.

## Documentation

| Document | Contents |
|---|---|
| [HOW_TO_RUN](docs/HOW_TO_RUN.md) | Step-by-step commands for every stage |
| [DATA_SOURCES](docs/DATA_SOURCES.md) | Sources, coverage, manual-download steps and how the rainfall series is stitched |
| [CLEANING_RULES](docs/CLEANING_RULES.md) | Every cleaning rule and why it exists |
| [EDA](docs/EDA.md) | Exploratory findings and charts |
| [MODELING](docs/MODELING.md) | Features, models, backtest design, tuning, LSTM and fuzzy logic |
| [TEXT2SQL](docs/TEXT2SQL.md) | Ask-your-data design, security layers and evaluation |
| [SERVING](docs/SERVING.md) | API and dashboard design, Docker setup |
| [MONITORING](docs/MONITORING.md) | Weekly refresh, monitoring checks and the first live run |

## License

The code is released under the [MIT License](LICENSE). The datasets belong to their publishers (IMD, the Ministry of Agriculture, MoSPI, Open-Meteo) and are covered by their own terms; see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
