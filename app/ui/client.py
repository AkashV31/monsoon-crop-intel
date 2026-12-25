"""HTTP client for the dashboard. Every number on screen comes through here, never from the database.

* ``call`` returns ``(status, body)`` and never raises: use it when the page handles the error itself.
* ``get`` is cached and raises :class:`ApiError`: use it for data the page cannot do without.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlsplit

import httpx
import streamlit as st

from common.config import get_settings

log = logging.getLogger("app.dashboard")

CFG = get_settings()["serving"]
API = os.getenv(CFG["api_url_env"], CFG["default_api_url"]).rstrip("/")
TIMEOUT_S = 120        # /ask can wait on LLM retries
CACHE_TTL_S = 600


class ApiError(RuntimeError):
    """The API was unreachable or returned an error. The message is safe to show."""


def call(method: str, route: str, **kw) -> tuple[int, Any]:
    """Call the API and return (status, body). Status 0 means the API could not be reached."""
    try:
        r = httpx.request(method, f"{API}{route}", timeout=TIMEOUT_S, **kw)
    except httpx.HTTPError as e:
        log.error("API call %s %s failed: %s", method, route, e)
        return 0, {"detail": f"The API at {API} is not reachable ({type(e).__name__}). "
                             f"Start it with: python -m uvicorn app.api:app --port {urlsplit(API).port or 80}"}
    try:
        return r.status_code, r.json()
    except ValueError:   # non-JSON body, e.g. a proxy error page
        log.error("API call %s %s returned non-JSON (HTTP %d)", method, route, r.status_code)
        return r.status_code, {"detail": r.text[:300]}


def error_text(code: int, body: Any) -> str:
    """Readable message from an error response (FastAPI puts a list in ``detail`` for schema errors)."""
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail or f"The API returned HTTP {code}.")


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False)
def get(route: str, **params) -> Any:
    """GET a route and return its JSON body. Failures raise, so they are never cached."""
    code, body = call("GET", route, params=params or None)
    if code != 200:
        raise ApiError(error_text(code, body))
    return body
