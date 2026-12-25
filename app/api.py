"""FastAPI service: yield forecasts, drought risk, state clusters, dashboard data and ask-your-data.

Run: ``uvicorn app.api:app --port 8000``  ->  interactive docs at http://localhost:8000/docs
All data access is read-only. Errors in user input return 400/404 with a readable message.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import services as svc
from common.config import PROJECT_ROOT, get_settings
from common.logging_setup import setup_logging

log = logging.getLogger("app.api")
STATE: dict[str, Any] = {}   # "yield": YieldService, set at startup; "llm": LLM client, set by the first /ask


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the yield model once at startup and keep it in STATE for every request."""
    setup_logging()
    t0 = time.perf_counter()
    STATE["yield"] = svc.YieldService()
    log.info("Yield model loaded in %.1f s", time.perf_counter() - t0)
    yield
    STATE.clear()


app = FastAPI(title="Monsoon & Crop Yield Intelligence API", version="1.0.0", lifespan=lifespan,
              description="Kharif yield forecasts, fuzzy drought risk, state clusters and natural-language "
                          "questions over Indian rainfall, crop and CPI data (all real public data).")


# ------------------------------------------------------------------ error handling
# Expected errors (bad input, unknown state/crop) become 4xx with a readable message and a WARNING log line.
# Anything else is a bug or an outage: it is logged with the full traceback and returned as a generic 500,
# so internal details (paths, SQL, stack frames) never reach the client.
@app.exception_handler(svc.NotFoundError)
async def _not_found(req: Request, e: svc.NotFoundError) -> JSONResponse:
    log.warning("404 %s %s: %s", req.method, req.url.path, e)
    return JSONResponse(status_code=404, content={"detail": str(e)})


@app.exception_handler(svc.BadRequestError)
async def _bad_request(req: Request, e: svc.BadRequestError) -> JSONResponse:
    log.warning("400 %s %s: %s", req.method, req.url.path, e)
    return JSONResponse(status_code=400, content={"detail": str(e)})


@app.exception_handler(Exception)
async def _unhandled(req: Request, e: Exception) -> JSONResponse:
    log.exception("Unhandled error on %s %s", req.method, req.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error; see the API logs."})


def _records(df) -> list[dict[str, Any]]:
    # JSON has no NaN. The cast to object matters: a float column would turn None straight back into NaN.
    return df.astype(object).where(df.notna(), None).to_dict("records")


# ------------------------------------------------------------------ request / response models
class YieldRequest(BaseModel):
    """Body of POST /predict/yield. Omit monsoon_dep_pct to use observed rainfall."""
    state: str = Field(examples=["Punjab"])
    crop: str = Field(examples=["Rice"])
    crop_year: int = Field(examples=[2023], description="Season start year (2023 = 2023-24).")
    monsoon_dep_pct: float | None = Field(
        default=None, examples=[-25.0],
        description="Optional what-if Jun-Sep rainfall departure from normal (%). Omit to use observed rain.")


class YieldResponse(BaseModel):
    """Forecast plus the context needed to judge it (trend, last year, backtest error)."""
    state: str
    crop: str
    crop_year: int
    predicted_yield_t_ha: float
    trend_yield_t_ha: float
    last_year_yield_t_ha: float | None
    actual_yield_t_ha: float | None
    monsoon_dep_pct: float
    rain_source: str
    in_training_data: bool
    model: str
    backtest_mape_pct: float | None
    notes: list[str]


class DroughtScenario(BaseModel):
    """Body of POST /drought-risk/scenario: a rainfall what-if for the fuzzy model."""
    seasonal_dep: float = Field(ge=-100, le=150, examples=[-30.0], description="Jun-Sep departure (%)")
    worst_month_dep: float = Field(ge=-100, le=150, examples=[-60.0], description="Driest month's departure (%)")
    sensitivity: float | None = Field(default=None, ge=-1, le=1,
                                      description="Yield-rain rank correlation; omit and give state to look it up")
    state: str | None = Field(default=None, examples=["Karnataka"])


class AskRequest(BaseModel):
    """Body of POST /ask: one plain-English question about the warehouse."""
    question: str = Field(min_length=1, examples=["Which 5 states had the biggest monsoon deficit in 2023?"])


# ------------------------------------------------------------------ endpoints
@app.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    """Liveness probe used by the Docker healthcheck; reports which model is loaded."""
    ys = STATE.get("yield")
    return {"status": "ok" if ys else "starting", "model": ys.cfg["yield_model_label"] if ys else None}


@app.get("/meta/states", tags=["meta"])
def meta_states() -> list[str]:
    """All state names known to the warehouse."""
    return svc.states()


@app.get("/meta/series", tags=["meta"])
def meta_series() -> list[dict[str, Any]]:
    """State-crop pairs that have a yield model, with the years of observed yield."""
    return _records(STATE["yield"].series())


@app.post("/predict/yield", response_model=YieldResponse, tags=["predictions"])
def predict_yield(req: YieldRequest) -> YieldResponse:
    """Forecast kharif yield (t/ha). With ``monsoon_dep_pct`` it becomes a rainfall what-if scenario."""
    f = STATE["yield"].forecast(req.state, req.crop, req.crop_year, req.monsoon_dep_pct)
    return YieldResponse(**f.__dict__)


@app.get("/drought-risk", tags=["drought"])
def get_drought_risk(state: str | None = None, year: int | None = Query(default=None, ge=1900, le=2100)
                     ) -> list[dict[str, Any]]:
    """Fuzzy-logic drought risk (0-100) and band per state-year, filtered by state and/or year."""
    return _records(svc.drought_risk(state, year))


@app.post("/drought-risk/scenario", tags=["drought"])
def drought_risk_scenario(req: DroughtScenario) -> dict[str, Any]:
    """Score a hypothetical monsoon with the fuzzy model, including each input's fuzzy memberships."""
    return svc.drought_scenario(req.seasonal_dep, req.worst_month_dep, req.sensitivity, req.state)


@app.get("/clusters", tags=["clusters"])
def get_clusters() -> list[dict[str, Any]]:
    """K-Means cluster and profile of every clustered state."""
    return _records(svc.clusters())


@app.get("/clusters/{state}", tags=["clusters"])
def get_cluster(state: str) -> dict[str, Any]:
    """The cluster a state belongs to and the other states in it."""
    df = svc.clusters(state)
    return {"state": state, "cluster": int(df.cluster.iloc[0]),
            "peers": [s for s in df.state if s != state], "profile": _records(df[df.state == state])[0]}


@app.get("/dashboard/kpis", tags=["dashboard"])
def dashboard_kpis() -> dict[str, Any]:
    """Headline numbers for the dashboard header (latest season)."""
    return svc.kpis()


@app.get("/dashboard/rainfall", tags=["dashboard"])
def dashboard_rainfall(state: str | None = None) -> list[dict[str, Any]]:
    """Monsoon series for one state, or the all-India summary per year when state is omitted."""
    df = svc.rainfall(state)
    if df.empty:
        raise HTTPException(404, f"No rainfall for '{state}'.")
    return _records(df)


@app.get("/dashboard/yield-history", tags=["dashboard"])
def dashboard_yield_history(state: str, crop: str) -> list[dict[str, Any]]:
    """Observed kharif yield (t/ha) per crop year for one modelled state-crop series."""
    return _records(STATE["yield"].yield_history(state, crop))


@app.get("/dashboard/models", tags=["dashboard"])
def dashboard_models() -> list[dict[str, Any]]:
    """Out-of-sample 2015-2022 backtest metrics of every model."""
    return _records(svc.model_comparison())


@app.get("/monitoring/summary", tags=["monitoring"])
def monitoring_summary() -> dict[str, Any]:
    """Latest monitoring result (freshness, data quality, drift, performance) written by the weekly refresh."""
    f = PROJECT_ROOT / get_settings()["monitoring"]["report_json"]
    if not f.exists():
        raise HTTPException(404, "No monitoring run yet. Run: python -m monitoring.run_monitoring")
    return json.loads(f.read_text(encoding="utf-8"))


@app.post("/ask", tags=["ask your data"])
def ask_data(req: AskRequest) -> dict[str, Any]:
    """Natural-language question -> validated read-only SQL -> answer. The SQL is always returned.

    Returns 503 if no LLM credentials are configured (set LLM_API_KEY in .env)."""
    # Imported here so the other routes work even if an LLM package is missing.
    from text2sql.llm import LLMError, get_llm
    from text2sql.service import ask

    try:
        llm = STATE.get("llm") or get_llm()   # built once, then reused across requests
    except LLMError as e:
        log.error("/ask unavailable - LLM not configured: %s", e)
        raise HTTPException(503, str(e)) from e
    STATE["llm"] = llm
    res = ask(req.question, llm)   # never raises: failures come back as res.status == "error"
    if res.status == "error" and "credentials" in res.answer.lower():
        raise HTTPException(503, res.answer)
    return res.to_dict()


def main() -> None:
    """Run the API with uvicorn using host/port from settings.yaml."""
    import uvicorn

    s = get_settings()["serving"]
    uvicorn.run("app.api:app", host=s["api_host"], port=s["api_port"])


if __name__ == "__main__":
    main()
