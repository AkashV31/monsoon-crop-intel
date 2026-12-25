# Phase 7 — weekly refresh, monitoring, CI

Code: [`pipelines/refresh.py`](../pipelines/refresh.py), [`monitoring/`](../monitoring) ·
Config: `monitoring` and `refresh` in `config/settings.yaml` · Tests: [`tests/test_monitoring.py`](../tests/test_monitoring.py)
· Latest report: [`docs/results/monitoring_report.md`](results/monitoring_report.md)

## Weekly refresh (`python -m pipelines.refresh`)
```mermaid
flowchart TD
    A[Snapshot coverage<br/>newest rain day, CPI month, crop year] --> B[Re-download changing sources<br/>failure = keep previous file]
    B --> C[Back up warehouse] --> D[Rebuild raw → clean → analytics<br/>+ data-quality checks]
    D -->|error-level check fails| R[Restore backup, exit 1]
    D --> E{New crop year or<br/>monsoon season?}
    E -->|yes| F[Retrain Phase 3 + 4<br/>saved tuning]
    E -->|no| G
    F --> G[Monitoring + log next-season forecasts]
    G --> H[Append refresh_history.jsonl]
```
- **Safe by default:** a lock file stops two refreshes running together; a failed download keeps the old file;
  failed data-quality checks roll the warehouse back; the last 2 backups are kept.
- **Cheap when nothing changed:** retraining (~10 min with LSTM) only runs when new seasons arrive (`--retrain auto`).
- **Scheduling:** `scripts/schedule_weekly_refresh.ps1` registers a Monday 06:00 Windows task (cron line in the
  script header for Linux/macOS), or `docker compose --profile build run --rm refresh`.
  It is not a GitHub Actions cron job because the IMD sub-divisional rainfall file (1901-2017) is a manual
  download from data.gov.in and is not committed to the repository.

## What is monitored (`python -m monitoring.run_monitoring`)
| Section | Check | Why this method |
|---|---|---|
| Freshness | Age of newest record per source vs a per-source limit | Each source publishes on its own lag (crop statistics ~2 years) |
| Data quality | Failed checks from the pipeline's quality suite | Already run on every rebuild; surfaced in one place |
| Drift — history features | PSI on training deciles + KS test, against the last 10 training years; share outside training range | Rows from different series are roughly independent; older rows have shorter histories, so the reference is recent |
| Drift — rainfall features | Season mean ranked among training seasons (percentile, z); beyond training extremes = alert | All rows of one season share one monsoon, so row-level PSI flags almost every season |
| Drift — categories | Unseen states / crops | The one-hot encoder would silently ignore them |
| Performance — backtest | Shipped model's MAPE per test year vs naive last-year | Shows whether the model's edge is stable over time |
| Performance — live | First logged forecast for each state-crop-year vs the actual published later | Honest live error: forecasts are logged before actuals exist, and only the first one counts |

Statuses are ok / warn / alert, thresholds in config; the overall status is the worst section.
The API serves the latest summary at `GET /monitoring/summary` and the dashboard shows it on the System health page.

## CI (`.github/workflows/ci.yml`)
1. `lint-and-test`: ruff + pytest. Tests that need the built warehouse skip themselves.
2. `docker`: validate `docker-compose.yml`, build the serving image, import every serving module and start the dashboard inside it.

CI has no warehouse or trained models, so `tests/test_api.py` is skipped there. Run the full suite locally before pushing.

## First real run — 2026-12-11
Refresh took 6.3 min: all 4 downloads succeeded, the only new data was 2 days of Open-Meteo weather, so
retraining was correctly skipped and 117 next-season (2023-24) forecasts were logged for later live scoring.
Monitoring status **ALERT**, and every flag is a real finding, not a bug:
- **Freshness (warn):** the IMD state daily rainfall file on India Data Portal stops at 2024-01-18; the
  base-2012 CPI series returned by the MoSPI API stops at 2025-12 (to be checked whether MoSPI moved to a new
  base year); crop statistics end at crop year 2022. Re-downloading weekly cannot fix stale upstream data;
  the monitor makes it visible.
- **Drift (alert):** August 2023 rainfall averaged −43 % across states vs a training range of −27 % to +14 %
  (z = −2.8). The 2023-24 forecasts depend on a rainfall value the model never saw, and tree models flatten
  beyond their training range, so those forecasts probably understate the dry-August effect.
  `lag2_gap` also shifted (PSI 0.47), but all its rows come from the same two seasons, so this is weak evidence.
- **Performance (ok):** the latest test year (2022) had 0.65× the backtest MAPE; no live pairs yet because
  2023-24 yields are not published.
