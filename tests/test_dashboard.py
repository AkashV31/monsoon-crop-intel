"""Dashboard tests: every page renders against a fake API. All values below are SYNTHETIC. No network."""

from __future__ import annotations

import csv
import logging

import httpx
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from app.ui import client  # noqa: E402
from app.ui.charts import STATE_TILES  # noqa: E402
from app.ui.theme import LIGHT, mix, rain_color  # noqa: E402
from common.config import path  # noqa: E402

RISK = [{"state": s, "year": 2023, "seasonal_dep": d, "worst_month_dep": d - 20, "sensitivity": 0.2, "risk_score": r,
         "risk_band": b} for s, d, r, b in [("Punjab", -30.0, 80.0, "severe"), ("Kerala", 25.0, 10.0, "low")]]
FORECAST = {"state": "Punjab", "crop": "Rice", "crop_year": 2023, "predicted_yield_t_ha": 4.0, "trend_yield_t_ha": 4.1,
            "last_year_yield_t_ha": 3.9, "actual_yield_t_ha": None, "monsoon_dep_pct": -11.0, "rain_source": "observed",
            "in_training_data": False, "model": "test", "backtest_mape_pct": 9.0, "notes": ["a note"]}
ROUTES = {
    "/meta/states": ["Karnataka", "Punjab"],
    "/meta/series": [{"state": "Punjab", "crop": "Rice", "first_year": 1997, "last_year": 2022}],
    "/dashboard/kpis": {"latest_rain_year": 2023, "states_deficient": 1, "states_with_rain": 2,
                        "states_high_or_severe_risk": 1, "latest_crop_year": 2022, "rice_yield_t_ha": 3.0,
                        "rice_yield_change_pct": None},
    "/dashboard/models": [{"model": m, "MAE": 0.2, "RMSE": 0.3, "MAPE": e, "MdAPE": 9.0, "Area-WAPE": 11.0}
                          for m, e in [("XGBoost, GA tuned", 18.0), ("Naive: last year", 19.0)]],
    "/dashboard/rainfall": [{"year": y, "mean_departure_pct": d, "states_deficient": 1, "states": 2}
                            for y, d in [(2019, 5.0), (2020, None), (2023, -8.0)]],
    "/dashboard/yield-history": [{"crop_year": y, "yield_t_ha": 3.5} for y in (2021, 2022)],
    "/drought-risk": RISK,
    "/drought-risk/scenario": {"risk_score": 67.0, "risk_band": "high", "memberships": {"sensitivity": {"low": 0.4}}},
    "/predict/yield": FORECAST,
    "/monitoring/summary": {"as_of": "2026-01-01", "status": "warn", "sections": {"freshness": "warn", "drift": "ok"},
                            "stale_sources": [], "unusual_rain_features": [], "drifted_history_features": [],
                            "data_quality_failures": [], "next_season": 2023, "backtest_mape": 18.2,
                            "latest_backtest_year": 2022, "latest_year_mape_ratio": 0.7, "live_pairs": 0,
                            "live_mape": None, "forecasts_logged_total": 3},
}


def _page(name: str) -> None:
    """Script run by AppTest: one dashboard page (imports live inside because AppTest copies the source)."""
    from app.ui import views
    getattr(views, name)()


@pytest.fixture
def fake_api(monkeypatch):
    """Answer API calls from ROUTES; tests may override a route or read which calls were made."""
    routes, calls = dict(ROUTES), []

    def request(method, url, **kw):
        route = url.removeprefix(client.API)
        calls.append((route, kw))
        if isinstance(routes[route], Exception):
            raise routes[route]
        return httpx.Response(200, json=routes[route])

    monkeypatch.setattr(client.httpx, "request", request)
    client.get.clear()
    yield routes, calls
    client.get.clear()


@pytest.mark.parametrize("name", ["monsoon", "drought", "forecast", "accuracy", "ask", "health"])
def test_page_renders_without_errors(name, fake_api):
    at = AppTest.from_function(_page, args=(name,), default_timeout=30).run()
    assert not at.exception and not at.error


def test_year_picker_leaves_out_years_without_data(fake_api):
    at = AppTest.from_function(_page, args=("drought",), default_timeout=30).run()
    assert at.selectbox(key="risk_year").options == ["2023", "2019"]


def test_scenario_never_sends_a_driest_month_wetter_than_the_season(fake_api):
    _, calls = fake_api
    at = AppTest.from_function(_page, args=("drought",), default_timeout=30).run()
    at.slider[1].set_value(40).run()
    body = [kw["json"] for route, kw in calls if route == "/drought-risk/scenario"][-1]
    assert body["worst_month_dep"] == body["seasonal_dep"] and at.warning


def test_api_down_shows_a_message_not_a_traceback(fake_api):
    routes, _ = fake_api
    routes["/dashboard/rainfall"] = httpx.ConnectError("refused")
    at = AppTest.from_file("../app/dashboard.py", default_timeout=30).run()
    assert not at.exception and "not reachable" in at.error[0].value


def test_every_state_has_its_own_tile():
    with (path("mappings_dir") / "states.csv").open(encoding="utf-8") as fh:
        states = {r["state"] for r in csv.DictReader(fh) if r["type"] != "Aggregate"}
    cells = [(col, row) for _, col, row in STATE_TILES.values()]
    assert set(STATE_TILES) == states and len(set(cells)) == len(cells)


def test_rain_colour_scale():
    assert mix("#000000", "#ffffff", 0.5) == "#808080"
    assert rain_color(0, 60, LIGHT) == LIGHT.middle
    assert rain_color(-500, 60, LIGHT) == LIGHT.dry_deep and rain_color(60, 60, LIGHT) == LIGHT.wet_deep


def test_logging_setup_adds_handlers_once_across_threads(monkeypatch, tmp_path):
    """Regression: two dashboard sessions starting together logged every line twice."""
    from concurrent.futures import ThreadPoolExecutor

    from common import logging_setup

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(logging_setup, "path", lambda _: tmp_path / "test.log")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: logging_setup.setup_logging(), range(32)))
    assert len(root.handlers) == 2
    for h in root.handlers:
        h.close()
