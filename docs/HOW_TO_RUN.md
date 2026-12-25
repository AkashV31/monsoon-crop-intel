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

## 1. Check the code works (under a minute)
```powershell
.\.venv\Scripts\python -m pytest -q
```
Expect no failures. Before the data and models are built (steps 2-5), the tests that need them are reported as skipped.

## 2. Phase 1 — download + clean data into DuckDB (~2–5 min)
```powershell
.\.venv\Scripts\python -m ingestion.run_ingestion
.\.venv\Scripts\python -m pipelines.run_pipeline
```
Expect the last lines to report `25 checks, 0 errors, 0 warnings`. Output: `data/warehouse.duckdb`, `logs/cleaning_log.csv`.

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
**The easy way, also offline:** double-click `run.bat`, or run it in a terminal:
```powershell
.\run.bat
```
It takes 10-30 seconds and opens the dashboard. Close the window to stop it. On macOS or Linux: `.venv/bin/python scripts/run_local.py`.

### How the app runs

`run.bat` calls [`scripts/run_local.py`](../scripts/run_local.py), which does this:

1. Checks that `data/warehouse.duckdb` and the trained model exist. If not, it names the step to run.
2. Picks free ports, starting at 8000 (API) and 8501 (dashboard). If another project uses one, it takes the next.
3. Starts the **API**, which loads the model and the yield history into memory, and waits until it answers.
4. Starts the **dashboard**, tells it the API's address through `API_URL`, and opens the browser.
5. Keeps running. When the window is closed, or one of the two programs stops, it stops both.

```mermaid
flowchart LR
    B[Browser] -->|page| D[Dashboard<br/>Streamlit]
    D -->|HTTP request| A[API<br/>FastAPI]
    A -->|reads| W[(data/warehouse.duckdb)]
    A -->|loaded at start| M[trained model]
    A -.only for Ask the data.-> L[LLM on the internet]
```

All of this happens on your computer, and both programs accept connections only from it.

| Needs internet | Works offline |
|---|---|
| Installing packages, downloading data, the weekly refresh, building the Docker image | Monsoon, Drought risk, Yield forecast, Model accuracy and System health |
| Ask the data (it calls Claude or Gemini) | Rebuilding the warehouse and the models from files already downloaded |

### Start them by hand
Two terminals (data and models from steps 2-5 must exist):
```powershell
.\.venv\Scripts\python -m uvicorn app.api:app --port 8000
```
```powershell
.\.venv\Scripts\python -m streamlit run app/dashboard.py
```
Open http://localhost:8501 (dashboard) and http://localhost:8000/docs (try the API in the browser).
If another program already uses one of these ports, start the API with `--port 8010`, set
`$env:API_URL = "http://127.0.0.1:8010"` in the second terminal, and start the dashboard with `--server.port 8510`.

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
Read `docs/results/monitoring_report.md`, or open the System health page in the dashboard. Restart the API after a refresh so forecasts use the new data.
To run it every Monday at 06:00 automatically (creates a Windows scheduled task for your user):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule_weekly_refresh.ps1
```

## 6. Look at the results yourself
```powershell
.\.venv\Scripts\python -c "import duckdb; c=duckdb.connect('data/warehouse.duckdb', read_only=True); print(c.sql('SELECT state, year, round(risk_score,1) AS risk, risk_band FROM analytics.drought_risk WHERE year = 2023 ORDER BY risk DESC LIMIT 10').df().to_string())"
```
Open the tables: `docs/results/phase3_results.md`, `docs/results/phase4_results.md`; the write-up: `docs/MODELING.md`.

## Reading the output
* **MAPE** = average % error of the yield forecast (lower is better). **MdAPE** = median % error.
* **dMAPE … CI** = difference vs a baseline in percentage points with a 95% interval; if the interval
  contains 0 the difference is not significant.
* **AUC** (fuzzy validation) = how well a score ranks yield-loss years above normal ones; 0.5 = coin flip.
* `No eligible test rows for 2020` is expected: the source has no 2020 rainfall.
