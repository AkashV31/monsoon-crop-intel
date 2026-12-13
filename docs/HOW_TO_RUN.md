# How to run everything (Windows PowerShell)

Run every command from the project folder (`DS Pipeline`). Times are on a normal laptop CPU.

## 0. One-time setup
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,eda,app]"
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Manual step: download the IMD sub-divisional rainfall CSV (1901–2017) from data.gov.in and put it in
`data/raw/imd_subdivision/` (see [DATA_SOURCES.md](DATA_SOURCES.md)). Everything else downloads itself.

## 1. Check the code works (5 seconds)
```powershell
.\.venv\Scripts\python -m pytest -q
```
Expect `54 passed`.

## 2. Phase 1 — download + clean data into DuckDB (~2–5 min)
```powershell
.\.venv\Scripts\python -m ingestion.run_ingestion
.\.venv\Scripts\python -m pipelines.run_pipeline
```
Expect "25/25 data-quality checks passed". Output: `data/warehouse.duckdb`, `logs/cleaning_log.csv`.

## 3. Phase 2 — EDA notebook (~1 min)
```powershell
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.cwd=notebooks notebooks/01_eda.ipynb
```
Or open `notebooks/01_eda.ipynb` in VS Code / Jupyter. Charts land in `docs/figures/`.

## 4. Phase 3 — features, baselines, ML + ARIMA, clustering (~5 min)
```powershell
.\.venv\Scripts\python -m models.run_phase3
```
Prints the results table. Saved: `docs/results/phase3_results.md`, `docs/figures/phase3_*.png`, `models/artifacts/`.

## 5. Phase 4 — GA tuning, LSTM, fuzzy drought risk
Fast (~2 min, reuses the saved tuning search):
```powershell
.\.venv\Scripts\python -m models.run_phase4 --reuse-tuning
```
Full (~25 min, reruns 600 tuning evaluations):
```powershell
.\.venv\Scripts\python -m models.run_phase4
```
Saved: `docs/results/phase4_results.md`, `docs/figures/phase4_*.png`, `analytics.drought_risk` in DuckDB.

## 5b. Phase 5 — ask your data in plain English
Needs an LLM key. Copy `.env.example` to `.env`, set `LLM_PROVIDER` (`anthropic` or `google`) and put the key
after `LLM_API_KEY=` (never commit `.env`; it is git-ignored). Claude keys: console.anthropic.com (or sign in with
`ant auth login` and leave the key blank). Gemini keys: https://aistudio.google.com/apikey.
```powershell
.\.venv\Scripts\python -m text2sql "Which 5 states had the biggest monsoon deficit in 2023?"
```
Score it on the 15 reference questions (about 30 API calls; writes `docs/results/phase5_text2sql_eval*`):
```powershell
.\.venv\Scripts\python -m text2sql.evaluate
```
No key yet? `python -m text2sql.evaluate --gold-only` shows the correct answers, and `pytest tests/test_text2sql.py` runs the safety tests.

## 5c. Phase 6 — API and dashboard
Two terminals (data and models from steps 2-5 must exist):
```powershell
.\.venv\Scripts\python -m uvicorn app.api:app --port 8000
```
```powershell
.\.venv\Scripts\python -m streamlit run app/dashboard.py
```
Open http://localhost:8501 (dashboard) and http://localhost:8000/docs (try the API in the browser).

Or with Docker Desktop running:
```powershell
docker compose up --build
```
Stop it with `docker compose down`. To build the data inside Docker instead of locally:
`docker compose --profile build run --rm pipeline` (downloads data; ~10 min).

## 5d. Phase 7 — weekly refresh and monitoring
Run a refresh now (downloads, rebuilds with rollback on failed checks, retrains only if new seasons arrived,
then monitors; ~5 min when nothing new arrived):
```powershell
.\.venv\Scripts\python -m pipelines.refresh
```
Only the monitoring report (no downloads):
```powershell
.\.venv\Scripts\python -m monitoring.run_monitoring
```
Read `docs/results/monitoring_report.md`, or the Monitoring tab in the dashboard.
To run it every Monday at 06:00 automatically (creates a Windows scheduled task for your user):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule_weekly_refresh.ps1
```

## 6. Look at the results yourself
```powershell
.\.venv\Scripts\python -c "import duckdb; c=duckdb.connect('data/warehouse.duckdb', read_only=True); print(c.sql('SELECT state, year, round(risk_score,1) AS risk, risk_band FROM analytics.drought_risk WHERE year = 2023 ORDER BY risk DESC LIMIT 10'))"
```
Open the tables: `docs/results/phase3_results.md`, `docs/results/phase4_results.md`; the write-up: `docs/MODELING.md`.

## Reading the output
* **MAPE** = average % error of the yield forecast (lower is better). **MdAPE** = median % error.
* **dMAPE … CI** = difference vs a baseline in percentage points with a 95% interval; if the interval
  contains 0 the difference is not significant.
* **AUC** (fuzzy validation) = how well a score ranks yield-loss years above normal ones; 0.5 = coin flip.
* `No eligible test rows for 2020` is expected: the source has no 2020 rainfall.
