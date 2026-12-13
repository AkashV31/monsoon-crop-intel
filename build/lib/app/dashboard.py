"""Streamlit dashboard. Talks only to the FastAPI service (API_URL env var), never to the database.

Run: ``streamlit run app/dashboard.py``  (start the API first: ``uvicorn app.api:app``)
"""

from __future__ import annotations

import logging
import os
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from common.config import get_settings
from common.logging_setup import setup_logging
from common.viz import INK_2, NEUTRAL, SERIES

setup_logging()   # idempotent: Streamlit re-runs this script on every interaction
log = logging.getLogger("app.dashboard")

CFG = get_settings()["serving"]
API = os.getenv(CFG["api_url_env"], CFG["default_api_url"]).rstrip("/")
DRY, WET = "#ec4647", "#338ced"                      # diverging poles (deficit / surplus)
RISK_COLORS = {"low": "#f5c4c4", "moderate": "#f08a8a", "high": "#d43d3e", "severe": "#8c1f20"}  # one-hue ramp

st.set_page_config(page_title="Monsoon & Crop Yield Intelligence", layout="wide")


# ------------------------------------------------------------------ API helpers
def call(method: str, route: str, **kw) -> tuple[int, Any]:
    """Call the API; return (status, body). Status 0 means the API could not be reached."""
    try:
        r = httpx.request(method, f"{API}{route}", timeout=120, **kw)
    except httpx.HTTPError as e:
        log.error("API call %s %s failed: %s", method, route, e)
        return 0, {"detail": f"API unreachable at {API} ({type(e).__name__}). Is it running?"}
    try:
        return r.status_code, r.json()
    except ValueError:   # non-JSON body, e.g. a proxy error page
        log.error("API call %s %s returned non-JSON (HTTP %d)", method, route, r.status_code)
        return r.status_code, {"detail": r.text[:300]}


@st.cache_data(ttl=600, show_spinner=False)
def get(route: str, **params) -> Any:
    """GET a route and return its JSON body, raising RuntimeError with the API's message on failure."""
    code, body = call("GET", route, params=params or None)
    if code != 200:
        raise RuntimeError(body.get("detail", f"HTTP {code}") if isinstance(body, dict) else f"HTTP {code}")
    return body


def show_error(e: Exception) -> None:
    """Log the error to the server console, show it in the page, and stop rendering this run."""
    log.warning("Dashboard error shown to user: %s", e)
    st.error(str(e))
    st.stop()


# ------------------------------------------------------------------ header + KPIs
st.title("Monsoon & Crop Yield Intelligence — India")
st.caption("Real public data: IMD rainfall, Ministry of Agriculture crop statistics, MoSPI state CPI. "
           "Yield forecasts are kharif state-level; see the Models tab for their measured error.")

try:
    k = get("/dashboard/kpis")
    models = pd.DataFrame(get("/dashboard/models"))
except RuntimeError as e:
    show_error(e)

shipped = models[models.model.str.contains("GA tuned", regex=False)]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Deficient monsoon {k['latest_rain_year']}",
          f"{k['states_deficient']} of {k['states_with_rain']}",
          help="States with Deficient or Large Deficient Jun-Sep rainfall (IMD categories)")
c2.metric(f"High/severe risk {k['latest_rain_year']}", f"{k['states_high_or_severe_risk']} states",
          help="States in the high or severe band of the fuzzy drought-risk score")
c3.metric(f"Rice yield {k['latest_crop_year']}-{str(k['latest_crop_year'] + 1)[-2:]}",
          f"{k['rice_yield_t_ha']} t/ha", f"{k['rice_yield_change_pct']:+.1f}% vs previous year")
if not shipped.empty:
    c4.metric("Forecast error (MAPE)", f"{shipped.MAPE.iloc[0]:.1f}%",
              f"{shipped.MAPE.iloc[0] - models[models.model == 'Naive: last year'].MAPE.iloc[0]:+.1f} pp vs last-year",
              delta_color="inverse", help="Shipped GA-tuned XGBoost, 2015-2022 out-of-sample backtest")

tab_rain, tab_risk, tab_models, tab_pred, tab_ask, tab_mon = st.tabs(
    ["Rainfall", "Drought risk", "Model comparison", "Yield prediction", "Ask your data", "Monitoring"])

# ------------------------------------------------------------------ rainfall
with tab_rain:
    states = get("/meta/states")
    choice = st.selectbox("Region", ["All India (mean of states)"] + states, key="rain_state")
    start = st.slider("From year", 1901, 2020, 1960, key="rain_start")
    if choice.startswith("All India"):
        df = pd.DataFrame(get("/dashboard/rainfall"))
        df = df.rename(columns={"mean_departure_pct": "departure_pct"})
        title = "Monsoon (Jun-Sep) rainfall departure from normal, mean across states (%)"
        tip = ["year", alt.Tooltip("departure_pct:Q", format="+.1f", title="Departure %"),
               alt.Tooltip("states_deficient:Q", title="States deficient"), "states:Q"]
    else:
        try:
            df = pd.DataFrame(get("/dashboard/rainfall", state=choice))
        except RuntimeError as e:
            show_error(e)
        df = df.rename(columns={"monsoon_departure_pct": "departure_pct"})
        title = f"{choice}: monsoon (Jun-Sep) rainfall departure from normal (%)"
        tip = ["year", alt.Tooltip("departure_pct:Q", format="+.1f", title="Departure %"),
               alt.Tooltip("monsoon_rain_mm:Q", format=",.0f", title="Rain (mm)"),
               alt.Tooltip("monsoon_normal_mm:Q", format=",.0f", title="Normal (mm)"), "imd_category", "rain_source"]
    df = df[df.year >= start].dropna(subset=["departure_pct"])
    df["sign"] = (df.departure_pct >= 0).map({True: "Above normal", False: "Below normal"})
    bars = alt.Chart(df, title=title).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("year:O", axis=alt.Axis(labelAngle=0, values=list(range(1900, 2030, 10)), title=None)),
        y=alt.Y("departure_pct:Q", title="Departure from normal (%)"),
        color=alt.Color("sign:N", scale=alt.Scale(domain=["Below normal", "Above normal"], range=[DRY, WET]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=tip)
    st.altair_chart(bars + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK_2).encode(y="y:Q"),
                    use_container_width=True)
    st.caption("2020 is missing in the source data. 2018-2023 state values are calibrated from daily gridded data "
               "(see docs/DATA_SOURCES.md).")
    with st.expander("Table"):
        st.dataframe(df.drop(columns="sign"), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ drought risk
with tab_risk:
    left, right = st.columns([3, 2])
    with left:
        year = st.selectbox("Year", list(range(k["latest_rain_year"], 1950, -1)), key="risk_year")
        try:
            risk = pd.DataFrame(get("/drought-risk", year=year))
        except RuntimeError as e:
            show_error(e)
        chart = alt.Chart(risk, title=f"Fuzzy drought risk score by state, {year} (0-100)").mark_bar(
            cornerRadiusEnd=2).encode(
            y=alt.Y("state:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=180)),
            x=alt.X("risk_score:Q", title="Risk score", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("risk_band:N", scale=alt.Scale(domain=list(RISK_COLORS), range=list(RISK_COLORS.values())),
                            legend=alt.Legend(title="Band", orient="top")),
            tooltip=["state", alt.Tooltip("risk_score:Q", format=".1f"), "risk_band",
                     alt.Tooltip("seasonal_dep:Q", format="+.1f", title="Season departure %"),
                     alt.Tooltip("worst_month_dep:Q", format="+.1f", title="Driest month %"),
                     alt.Tooltip("sensitivity:Q", format=".2f", title="Rain sensitivity ρ")])
        st.altair_chart(chart.properties(height=max(300, 22 * len(risk))), use_container_width=True)
        st.caption("Honest note: on 2015-2022 the score ranks yield-loss years about as well as raw rainfall "
                   "departure (AUC 0.57 vs 0.58). Its value is interpretability, not extra accuracy.")
    with right:
        st.subheader("What-if scenario")
        s_state = st.selectbox("State (sets rain sensitivity)", states,
                               index=states.index("Karnataka") if "Karnataka" in states else 0)
        seas = st.slider("Season (Jun-Sep) departure %", -80, 60, -25)
        worst = st.slider("Driest month departure %", -100, 60, -50)
        code, sc = call("POST", "/drought-risk/scenario",
                        json={"seasonal_dep": seas, "worst_month_dep": worst, "state": s_state})
        if code == 200:
            st.metric("Risk score", f"{sc['risk_score']:.0f} / 100")
            st.caption(f"Band: **{sc['risk_band']}** · rain sensitivity ρ for {s_state}: {sc['sensitivity']:+.2f}")
            st.dataframe(pd.DataFrame([(i, s, round(v, 2)) for i, sets in sc["memberships"].items()
                                       for s, v in sets.items() if v > 0], columns=["input", "fuzzy set", "membership"]),
                         hide_index=True, use_container_width=True)
        else:
            st.error(sc.get("detail"))

# ------------------------------------------------------------------ models
with tab_models:
    m = models.sort_values("MAPE")
    m["kind"] = m.model.map(lambda s: "Shipped (API)" if "GA tuned" in s
                            else "Naive baseline" if s.startswith("Naive") else "Other model")
    chart = alt.Chart(m, title="Yield forecast error, 2015-2022 out-of-sample (MAPE %, lower is better)").mark_bar(
        cornerRadiusEnd=2).encode(
        y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=320)),
        x=alt.X("MAPE:Q", title="MAPE (%)", scale=alt.Scale(zero=True)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Shipped (API)", "Other model", "Naive baseline"],
                                                 range=[SERIES[0], NEUTRAL, "#8a8a8a"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["model", alt.Tooltip("MAPE:Q", format=".2f"), alt.Tooltip("MdAPE:Q", format=".2f"),
                 alt.Tooltip("MAE:Q", format=".3f", title="MAE (t/ha)"), alt.Tooltip("Area-WAPE:Q", format=".2f")])
    st.altair_chart(chart.properties(height=40 * len(m)), use_container_width=True)
    st.caption("All models are within ~2 pp of the naive last-year forecast; rainfall adds no statistically "
               "significant skill at state level (Phase 3 ablation). Details: docs/MODELING.md.")
    st.dataframe(m.drop(columns="kind"), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ prediction
with tab_pred:
    series = pd.DataFrame(get("/meta/series"))
    a, b, c = st.columns(3)
    p_state = a.selectbox("State", sorted(series.state.unique()),
                          index=sorted(series.state.unique()).index("Punjab") if "Punjab" in set(series.state) else 0)
    crops = sorted(series[series.state == p_state].crop)
    p_crop = b.selectbox("Crop", crops, index=crops.index("Rice") if "Rice" in crops else 0)
    row = series[(series.state == p_state) & (series.crop == p_crop)].iloc[0]
    years = list(range(int(row.last_year) + CFG["forecast_horizon_years"], int(row.first_year) + 5, -1))
    p_year = c.selectbox("Crop year", years)
    use_scn = st.toggle("Use a rainfall scenario instead of observed rain")
    dep = st.slider("Monsoon departure from normal (%)", -60, 60, -20) if use_scn else None
    code, f = call("POST", "/predict/yield", json={"state": p_state, "crop": p_crop, "crop_year": p_year,
                                                   "monsoon_dep_pct": dep})
    if code != 200:
        st.warning(f.get("detail", f))
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted yield", f"{f['predicted_yield_t_ha']:.2f} t/ha",
                  f"{100 * (f['predicted_yield_t_ha'] / f['trend_yield_t_ha'] - 1):+.1f}% vs trend")
        m2.metric("Trend-only forecast", f"{f['trend_yield_t_ha']:.2f} t/ha")
        m3.metric("Last year's yield", f"{f['last_year_yield_t_ha']:.2f} t/ha" if f["last_year_yield_t_ha"] else "—")
        m4.metric("Actual yield", f"{f['actual_yield_t_ha']:.2f} t/ha" if f["actual_yield_t_ha"] else "—",
                  help=None if f["actual_yield_t_ha"] else "Not published yet in the source data")
        st.caption(f"{f['model']} · rainfall {f['monsoon_dep_pct']:+.1f}% ({f['rain_source']}) · typical error for "
                   f"{p_crop}: ±{f['backtest_mape_pct']}% (backtest MAPE)")
        for note in f["notes"]:
            st.info(note)
    h_code, h = call("GET", "/dashboard/yield-history", params={"state": p_state, "crop": p_crop})
    if h_code == 200 and h:
        hist = pd.DataFrame(h)
        line = alt.Chart(hist, title=f"{p_state} — {p_crop}: kharif yield (t/ha)").mark_line(
            color=SERIES[0], strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
            x=alt.X("crop_year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("yield_t_ha:Q", title="t/ha", scale=alt.Scale(zero=False)),
            tooltip=["crop_year", alt.Tooltip("yield_t_ha:Q", format=".2f")])
        layers = [line]
        if code == 200:
            pt = pd.DataFrame([{"crop_year": f["crop_year"], "yield_t_ha": f["predicted_yield_t_ha"], "label": "Forecast"}])
            layers.append(alt.Chart(pt).mark_point(shape="diamond", size=160, filled=True, color=SERIES[1]).encode(
                x="crop_year:O", y="yield_t_ha:Q", tooltip=["label", "crop_year", alt.Tooltip("yield_t_ha:Q", format=".2f")]))
        st.altair_chart(alt.layer(*layers), use_container_width=True)
        st.caption("Line: observed yield. Orange diamond: the model's forecast for the selected year.")

# ------------------------------------------------------------------ ask your data
with tab_ask:
    st.write("Ask a question about rainfall, crop yields, drought risk or inflation. An LLM writes one read-only "
             "SQL query over approved tables; the query is validated before it runs and is always shown.")
    q = st.text_input("Question", placeholder="Which 5 states had the biggest monsoon deficit in 2023?", max_chars=500)
    if st.button("Ask", type="primary", disabled=not q):
        with st.spinner("Writing and checking SQL…"):
            code, res = call("POST", "/ask", json={"question": q})
        if code == 503:
            st.warning(f"{res.get('detail')}  \nAdd credentials as described in docs/HOW_TO_RUN.md (section 5b).")
        elif code != 200:
            st.error(res.get("detail", res))
        else:
            for w in res["warnings"]:
                st.warning(w)
            (st.success if res["status"] == "ok" else st.warning)(res["answer"])
            if res["sql"]:
                st.code(res["sql"], language="sql")
            if res["rows"]:
                st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True,
                             use_container_width=True)
                if res["truncated"]:
                    st.caption("Results truncated to the row limit.")

# ------------------------------------------------------------------ monitoring
with tab_mon:
    code, mon = call("GET", "/monitoring/summary")
    if code != 200:
        st.info(mon.get("detail", "No monitoring run yet."))
    else:
        icon = {"ok": "✅ ok", "warn": "⚠️ warn", "alert": "🛑 alert", "n/a": "— n/a"}
        st.subheader(f"Overall: {icon.get(mon['status'], mon['status'])}  ·  as of {mon['as_of']}")
        cols = st.columns(len(mon["sections"]))
        for col, (name, status) in zip(cols, mon["sections"].items(), strict=True):
            col.metric(name.replace("_", " ").title(), icon.get(status, status))
        st.markdown(
            f"- **Stale sources:** {', '.join(mon['stale_sources']) or 'none'}\n"
            f"- **Unusual rainfall features for {mon['next_season']}:** {', '.join(mon['unusual_rain_features']) or 'none'}\n"
            f"- **Drifted history features:** {', '.join(mon['drifted_history_features']) or 'none'}\n"
            f"- **Backtest MAPE:** {mon['backtest_mape']}% · latest test year {mon['latest_backtest_year']} "
            f"ratio {mon['latest_year_mape_ratio']}\n"
            f"- **Live forecasts:** {mon['forecasts_logged_total']} logged, {mon['live_pairs']} scored against actuals"
            + (f" (MAPE {mon['live_mape']}%)" if mon["live_mape"] is not None else " (waiting for published yields)"))
        st.caption("Full report: docs/results/monitoring_report.md · produced by the weekly refresh (pipelines/refresh.py).")
