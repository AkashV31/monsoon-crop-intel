"""Streamlit dashboard entry point. Talks only to the FastAPI service, never to the database.

Run: ``streamlit run app/dashboard.py`` (start the API first: ``uvicorn app.api:app``). The API address comes
from the API_URL env var. Streamlit re-runs this file on every interaction: it draws the masthead, then the
one page that is open. Pages live in ``app/ui/views.py``.
"""

from __future__ import annotations

import logging

import streamlit as st

from app.ui import charts, views
from app.ui.client import ApiError
from app.ui.theme import CSS, palette
from common.logging_setup import setup_logging

setup_logging()   # idempotent, so safe on every re-run
log = logging.getLogger("app.dashboard")

st.set_page_config(page_title="Monsoon & Crop Yield Intelligence", page_icon=":material/rainy:", layout="wide")


def masthead() -> None:
    """Title and the 1901-to-now rain stripes, shown on every page."""
    st.html(CSS)
    st.html('<div class="mast"><h1>Monsoon &amp; Crop Yield Intelligence</h1>'
            "<p>How India's June-September rain and its kharif harvests move together, from public IMD, Ministry of "
            "Agriculture and MoSPI data.</p></div>")
    st.html(charts.rain_stripes(views.national_rain(), palette()))


page = st.navigation([
    st.Page(views.monsoon, title="Monsoon", icon=":material/rainy:", default=True),
    st.Page(views.drought, title="Drought risk", icon=":material/water_drop:", url_path="drought-risk"),
    st.Page(views.forecast, title="Yield forecast", icon=":material/grass:", url_path="yield-forecast"),
    st.Page(views.accuracy, title="Model accuracy", icon=":material/bar_chart:", url_path="model-accuracy"),
    st.Page(views.ask, title="Ask the data", icon=":material/forum:", url_path="ask"),
    st.Page(views.health, title="System health", icon=":material/monitor_heart:", url_path="health"),
], position="top")

try:
    masthead()
    page.run()
except ApiError as e:
    log.warning("Dashboard error shown to user: %s", e)
    st.error(str(e), icon=":material/error:")
