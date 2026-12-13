"""API error handling without the warehouse: expected errors map to 4xx and are logged at WARNING;
unexpected ones are logged with a traceback and returned as a generic 500 that leaks no internals."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app import services as svc
from app.api import app


@app.get("/_test/not-found", include_in_schema=False)
def _raise_not_found():
    raise svc.NotFoundError("No modelled series for Rice in Atlantis.")


@app.get("/_test/crash", include_in_schema=False)
def _raise_crash():
    raise RuntimeError("secret internal detail: /app/data/warehouse.duckdb")


@pytest.fixture(scope="module")
def client():
    # No `with` block: the startup hook (which loads the model from the warehouse) is not run.
    return TestClient(app, raise_server_exceptions=False)


def test_expected_error_is_404_and_logged(client, caplog):
    with caplog.at_level(logging.WARNING, logger="app.api"):
        r = client.get("/_test/not-found")
    assert r.status_code == 404 and "Atlantis" in r.json()["detail"]
    assert any(rec.levelno == logging.WARNING and "404" in rec.getMessage() for rec in caplog.records)


def test_unexpected_error_is_generic_500_with_logged_traceback(client, caplog):
    with caplog.at_level(logging.ERROR, logger="app.api"):
        r = client.get("/_test/crash")
    assert r.status_code == 500
    assert "secret" not in r.text and "warehouse" not in r.text       # nothing internal reaches the client
    rec = next(rec for rec in caplog.records if "Unhandled error" in rec.getMessage())
    assert rec.exc_info is not None                                   # full traceback is in the logs
