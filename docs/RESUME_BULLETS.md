# Resume bullets — Monsoon & Crop Yield Intelligence Platform (India)

Every number below comes from a run recorded in `docs/results/` or the docs it links to. Pick 3-5.

**Data engineering**
- Built a layered DuckDB warehouse (raw → clean → analytics, 25 automated data-quality checks) from 5 real public
  sources: 407K district-level crop records, 197K daily and 53K monthly rainfall rows (1901-2023) and 19K CPI
  rows, with a documented calibration to stitch IMD sub-divisional and daily rainfall series.

**Modelling**
- Forecast state-level kharif yields for 124 state-crop series with a leakage-free causal-trend target and an
  8-year expanding-window backtest. Random forest cut MAPE from 20.3 % (trend baseline) to 18.5 %
  (−1.9 pp, 95 % bootstrap CI [−3.0, −0.7]). An ablation showed rainfall adds no significant skill at state level,
  and I reported that.
- Hand-wrote a real-coded genetic algorithm (tournament selection, BLX-α crossover, elitism) to tune XGBoost.
  On equal 200-evaluation budgets it got within 0.1 pp of its best validation MAPE in 69 evaluations, against
  114 for random search; tuning cut test MAPE by 0.8 pp (CI [−1.3, −0.3]), with GA and random search tied.
- Benchmarked a PyTorch LSTM (5-seed ensemble, 18.7 % MAPE) and a hand-built 14-rule fuzzy drought-risk model.
  The fuzzy score's "severe" band had a 61 % yield-loss rate vs 22 % for "low".

**LLM / applied AI**
- Built a provider-agnostic natural-language-to-SQL feature (Claude or Gemini via one interface), with
  defence-in-depth against destructive SQL and prompt injection:
  - a sqlglot-based validator (read-only, allow-listed tables, no file/env functions)
  - a read-only, external-access-off DuckDB connection
  - structured JSON output
  - 43 tests, including 28 rejected attack queries and a simulated successful injection that changed nothing
  - on a 15-case reference set (Gemini 3.5 Flash-Lite) it answered 12/12 and refused all 3 unsafe or
    off-topic requests, with the warehouse unchanged.

**Engineering / MLOps**
- Shipped a FastAPI service (14 endpoints: forecasts, rainfall what-ifs, drought risk, clusters, ask-your-data)
  and a 6-tab Streamlit dashboard, containerised with Docker Compose. CI runs ruff, 141 pytest tests and a
  Docker build.
- Automated a weekly refresh with rollback on failed quality checks and retraining only when new seasons
  arrive, plus monitoring of freshness, drift (PSI/KS and a season-level anomaly test) and live forecast error.
  The first run flagged August 2023 rainfall (−43 %) as outside the entire training range.

_Verified 2026-12-13:_ `docker compose up` runs the API (healthy, 14 endpoints, forecasts and `/ask` answered) and the
6-tab dashboard locally. Be careful with the text-to-SQL result: 15 hand-written cases is a regression check, not an accuracy
estimate.
