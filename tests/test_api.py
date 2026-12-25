"""API tests against the real warehouse and model artifacts (skipped when they are not built,
e.g. in CI before the pipeline has run). The /ask test uses a fake LLM: no network."""

from __future__ import annotations

import pytest

from common.config import PROJECT_ROOT, get_settings, path

ART = PROJECT_ROOT / get_settings()["modeling"]["artifacts_dir"] / get_settings()["serving"]["yield_model"]
pytestmark = pytest.mark.skipif(not (path("warehouse").exists() and ART.exists()),
                                reason="warehouse / model artifacts not built")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_forecast_next_year_uses_observed_rain(client):
    r = client.post("/predict/yield", json={"state": "Punjab", "crop": "Rice", "crop_year": 2023})
    assert r.status_code == 200
    body = r.json()
    assert body["rain_source"] == "observed" and not body["in_training_data"]
    assert 0.5 * body["trend_yield_t_ha"] < body["predicted_yield_t_ha"] < 2 * body["trend_yield_t_ha"]


def test_scenario_drought_lowers_rainfed_cotton(client):
    def pred(dep):
        return client.post("/predict/yield", json={"state": "Maharashtra", "crop": "Cotton(Lint)",
                                                   "crop_year": 2023, "monsoon_dep_pct": dep}).json()
    dry, wet = pred(-40), pred(10)
    assert dry["rain_source"] == "scenario"
    assert dry["predicted_yield_t_ha"] < wet["predicted_yield_t_ha"]


@pytest.mark.parametrize("payload,code", [
    ({"state": "Atlantis", "crop": "Rice", "crop_year": 2023}, 404),
    ({"state": "Punjab", "crop": "Rice", "crop_year": 2030}, 400),
    ({"state": "Punjab", "crop": "Rice", "crop_year": 2023, "monsoon_dep_pct": 500}, 400),
    ({"state": "Punjab", "crop": "Rice"}, 422),
])
def test_forecast_bad_input(client, payload, code):
    assert client.post("/predict/yield", json=payload).status_code == code


def test_drought_risk_and_scenario(client):
    rows = client.get("/drought-risk", params={"year": 2023}).json()
    assert rows and all(r["year"] == 2023 for r in rows)
    assert client.get("/drought-risk", params={"state": "Nowhere"}).status_code == 404
    dry = client.post("/drought-risk/scenario", json={"seasonal_dep": -40, "worst_month_dep": -70, "state": "Karnataka"})
    ok = client.post("/drought-risk/scenario", json={"seasonal_dep": 5, "worst_month_dep": -5, "state": "Karnataka"})
    assert dry.json()["risk_score"] > ok.json()["risk_score"]
    assert dry.json()["risk_band"] in {"high", "severe"}


def test_clusters(client):
    r = client.get("/clusters/Maharashtra").json()
    assert "Maharashtra" not in r["peers"] and len(r["peers"]) >= 1
    assert client.get("/clusters/Atlantis").status_code == 404


def test_rainfall_for_one_state(client):
    """Regression: this route selected a column that does not exist, so every single state returned 500."""
    r = client.get("/dashboard/rainfall", params={"state": "Punjab"})
    assert r.status_code == 200 and {"monsoon_departure_pct", "rain_source"} <= set(r.json()[0])
    assert client.get("/dashboard/rainfall", params={"state": "Atlantis"}).status_code == 404


def test_state_list_holds_only_real_states(client):
    states = client.get("/meta/states").json()
    assert len(states) == 36 and "All India" not in states


def test_dashboard_endpoints(client):
    assert client.get("/dashboard/kpis").json()["latest_rain_year"] >= 2020
    assert len(client.get("/dashboard/rainfall").json()) > 100
    assert {"model", "MAPE"} <= set(client.get("/dashboard/models").json()[0])


def test_ask_with_fake_llm(client, monkeypatch):
    from app import api

    class Fake:
        model = "fake"

        def generate_json(self, system, user, schema):
            return {"sql": "SELECT state FROM analytics.drought_risk WHERE year = 2023 "
                           "ORDER BY risk_score DESC LIMIT 1", "explanation": "x", "cannot_answer": False}

        def generate_text(self, system, user):
            return "answer"

    monkeypatch.setitem(api.STATE, "llm", Fake())
    body = client.post("/ask", json={"question": "riskiest state in 2023?"}).json()
    assert body["status"] == "ok" and "analytics.drought_risk" in body["sql"] and len(body["rows"]) == 1
