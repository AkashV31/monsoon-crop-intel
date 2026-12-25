# Phase 6 — API and dashboard

Code: [`app/services.py`](../app/services.py) (read-only data + model layer), [`app/api.py`](../app/api.py) (FastAPI),
[`app/dashboard.py`](../app/dashboard.py) and [`app/ui/`](../app/ui) (Streamlit). Config: `serving` in `config/settings.yaml`.
Tests: [`tests/test_api.py`](../tests/test_api.py) (skipped when the warehouse / artifacts are not built, e.g. in CI).

## Endpoints
| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness + which yield model is loaded (used by the Docker healthcheck) |
| GET | `/meta/states`, `/meta/series` | Valid states; state-crop pairs with a yield model and their years |
| POST | `/predict/yield` | `{state, crop, crop_year, monsoon_dep_pct?}` → forecast (t/ha), trend-only forecast, last year, actual if known, rain source (`observed`/`scenario`), in-sample flag, crop's backtest MAPE, notes |
| GET | `/drought-risk?state=&year=` | Fuzzy drought-risk rows (score 0-100, band, inputs) |
| POST | `/drought-risk/scenario` | `{seasonal_dep, worst_month_dep, sensitivity? \| state}` → score, band, fuzzy memberships |
| GET | `/clusters`, `/clusters/{state}` | K-Means cluster profiles; a state's cluster and peers |
| GET | `/dashboard/kpis`, `/dashboard/rainfall`, `/dashboard/models`, `/dashboard/yield-history` | Data for the dashboard |
| GET | `/monitoring/summary` | Latest monitoring result (404 until monitoring has run once) |
| POST | `/ask` | Text-to-SQL (Phase 5). 503 with a setup message when no LLM credentials are configured |

Input errors return 400 (out of range) or 404 (unknown state / crop) with a readable `detail`; schema errors return 422.

## How a forecast is made
1. Full yield history of the state-crop series (same `load_base` filters as training).
2. Causal trend fitted on the 10 years **before** the forecast year; lag gaps from the last two years.
3. Rainfall features: observed Jun-Sep departures for that state-year, or, for a what-if, the given seasonal
   departure applied to every month (stated in the response notes).
4. The shipped model (GA-tuned XGBoost, chosen on validation years in Phase 4) predicts the log anomaly;
   forecast = trend × exp(anomaly).

The service can forecast one season past the last observed yield (2023-24 for most series), because 2023 monsoon
rainfall is observed. Years ≤ 2022 were in the training data and are flagged `in_training_data: true`.

## Design choices
- **Dashboard never touches the database**, only the API (`API_URL`), so the two can be deployed separately.
- **Read-only everywhere**: DuckDB opened `read_only`, data mounted `:ro` in Docker.
- **Honesty in the UI**: the Model accuracy page shows naive baselines next to the ML models; the Drought risk page states the
  AUC result; every forecast shows the crop's typical backtest error.
- **One colour language**: brown is dry, blue is wet, green is crop yield. Both light and dark palettes were checked for contrast
  and colour-blind separation.
- **State tiles instead of a geographic map**: small states stay readable, and no boundary data is needed.
- **Docker**: one image with two targets. `runtime` (no PyTorch, serving only) and `pipeline` (adds CPU PyTorch to
  rebuild data and models). Secrets come only from `.env` via `env_file`.

## Dashboard redesign (2026-12-25)
Six pages with their own addresses replaced the six tabs, with a new layout, colours and state tile maps. Rebuilding it brought
up problems that the earlier checks had missed:
- `/dashboard/rainfall?state=...` returned 500 for **every** state, because it selected a column that does not exist in that table.
  Earlier checks had only used the all-India default, and CI skips the API tests. Fixed, with a regression test.
- "All India" was offered as a state, which led to a 404. It is now left out of the list.
- The year 2020 could be selected although it has no rainfall. Only years with data are offered now.
- An error in one tab left the tabs after it blank. Pages are now independent.
- Every call took about 2 extra seconds on Windows, because `localhost` tries IPv6 first. The default address is now `127.0.0.1`.
- A dropped connection to Gemini gave a 500 error on Ask the data. Google's SDK had moved to a new HTTP package whose errors
  were not caught. It is now retried once and then explained.
- In Docker, the API showed the monitoring report from the day the image was built. `docs/results` is now mounted.

## Verified in Docker (2026-12-13, before the redesign)
`docker compose up -d --build` on Windows (Docker Desktop, WSL 2): the API reports healthy and lists 14 endpoints. `/predict/yield`
(Punjab rice 2023: 4.52 t/ha) and `/ask` (Gemini 3.5 Flash-Lite, from `.env`) answered from inside the container,
and all 6 dashboard tabs rendered without errors. This run found a real bug that the CI build job could not catch:
`streamlit run app/dashboard.py` imported the copy of the code pip installed in `site-packages`, so the dashboard
looked for `config/settings.yaml` there and crashed. Fixed by `ENV PYTHONPATH=/app` in the Dockerfile.

## Limitations
- Forecasts are state-level kharif yields; ±9-35 % typical error depending on crop (cotton worst).
- The what-if applies one departure to all four months; real monsoons are uneven.
- No authentication or rate limiting on the API: it is meant for local/demo use. Put it behind a gateway before
  exposing it publicly (especially `/ask`, which spends LLM credits).
- The API loads the model and history at startup (~5-15 s).
