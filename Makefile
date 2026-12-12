# Run `make <target>`. On Windows use Git Bash, or run the python commands directly.
PY ?= .venv/Scripts/python
ifeq ($(OS),)
PY = .venv/bin/python
endif

.PHONY: setup ingest pipeline phase1 eda phase3 phase4 ask eval-sql api dashboard up down refresh monitor test lint clean-db

setup:            ## create venv and install dependencies
	python -m venv .venv && $(PY) -m pip install -e ".[dev,app]"

ingest:           ## download / locate all raw datasets into data/raw
	$(PY) -m ingestion.run_ingestion

pipeline:         ## raw -> clean -> analytics in DuckDB + data-quality checks
	$(PY) -m pipelines.run_pipeline

phase1: ingest pipeline

phase3:           ## features, baselines, ML + ARIMA backtest, state clustering (~5 min)
	$(PY) -m models.run_phase3

phase4:           ## GA vs grid vs random tuning, LSTM, fuzzy drought risk (~30 min; needs .[dl])
	$(PY) -m models.run_phase4

ask:              ## text-to-SQL: make ask Q="Which state had the worst 2023 monsoon?" (needs LLM key in .env)
	$(PY) -m text2sql "$(Q)"

eval-sql:         ## score text-to-SQL on 15 reference questions (needs LLM key; calls the API ~30 times)
	$(PY) -m text2sql.evaluate

refresh:          ## weekly refresh: download, rebuild (rollback on failed checks), retrain if new data, monitor
	$(PY) -m pipelines.refresh

monitor:          ## monitoring report only (freshness, quality, drift, performance)
	$(PY) -m monitoring.run_monitoring

api:              ## FastAPI on :8000 (docs at http://localhost:8000/docs)
	$(PY) -m uvicorn app.api:app --port 8000

dashboard:        ## Streamlit dashboard on :8501 (start the API first)
	$(PY) -m streamlit run app/dashboard.py

up:               ## docker compose: API + dashboard (needs data/ and models/artifacts built)
	docker compose up --build -d

down:
	docker compose down

eda:              ## re-run the EDA notebook in place (writes charts to docs/figures)
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.cwd=notebooks notebooks/01_eda.ipynb

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

clean-db:         ## delete the warehouse (raw files are kept)
	rm -f data/warehouse.duckdb
