"""One function per dashboard page. ``app/dashboard.py`` registers them; only the open page runs.

A page that cannot load its data raises ApiError, which ``app/dashboard.py`` catches and shows, so one
failing endpoint never blanks another page.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.ui import charts
from app.ui.client import CFG, call, error_text, get
from app.ui.theme import palette

ALL_INDIA = "All India (average of states)"
EXAMPLES = ["Which 5 states had the biggest monsoon deficit in 2023?",
            "What was Punjab's average rice yield from 2015 to 2022?",
            "Which states were in the severe drought risk band in 2023?"]
STATUS = {"ok": ("green", ":material/check_circle:", "OK"), "warn": ("orange", ":material/warning:", "Warning"),
          "alert": ("red", ":material/error:", "Alert"), "n/a": ("gray", ":material/remove:", "Not available")}


# ------------------------------------------------------------------ shared helpers
def national_rain() -> pd.DataFrame:
    """All-India monsoon departure per year (2020 is present but empty)."""
    return pd.DataFrame(get("/dashboard/rainfall"))


def year_picker(key: str) -> int:
    """Year selector limited to years that have rainfall data, newest first."""
    df = national_rain().dropna(subset=["mean_departure_pct"])
    return st.selectbox("Monsoon year", sorted(df.year.astype(int), reverse=True), key=key)


def default_index(options: list[str], preferred: str) -> int:
    """Position of ``preferred`` in ``options``, or 0 when it is missing."""
    return options.index(preferred) if preferred in options else 0


def status_badge(status: str) -> None:
    """Status as icon + word + colour, so it never depends on colour alone."""
    color, icon, text = STATUS.get(status, ("gray", ":material/help:", status))
    st.badge(text, icon=icon, color=color)


# ------------------------------------------------------------------ monsoon
def _headline_numbers() -> None:
    k, models = get("/dashboard/kpis"), pd.DataFrame(get("/dashboard/models"))
    year, crop_year = k["latest_rain_year"], k["latest_crop_year"]
    a, b, c, d = st.columns(4)
    a.metric(f"States with a deficient monsoon, {year}", f"{k['states_deficient']} of {k['states_with_rain']}",
             help="June-September rain at least 20% below normal (IMD categories Deficient and Large Deficient).")
    b.metric(f"High or severe drought risk, {year}", f"{k['states_high_or_severe_risk']} states",
             help="Bands of the fuzzy drought-risk score. See the Drought risk page.")
    change = k["rice_yield_change_pct"]
    c.metric(f"National rice yield, {crop_year}-{(crop_year + 1) % 100:02d}", f"{k['rice_yield_t_ha']} t/ha",
             f"{change:+.1f}% on the year before" if change is not None else None)
    served = models[models.model.str.contains("GA tuned", regex=False)]
    naive = models[models.model == "Naive: last year"]
    if not served.empty and not naive.empty:
        error = served.MAPE.iloc[0]
        d.metric("Average forecast error", f"{error:.1f}%", f"{error - naive.MAPE.iloc[0]:+.1f} pts vs last year's yield",
                 delta_color="inverse", help="MAPE of the served model on 2015-2022, years it was not trained on.")


def monsoon() -> None:
    """Latest season at a glance, a tile map for any year, and the rainfall history of one region."""
    p = palette()
    _headline_numbers()

    st.subheader("Where it rained")
    left, right = st.columns([3, 2], gap="large")
    with right:
        year = year_picker("rain_year")
        rows = pd.DataFrame(get("/drought-risk", year=year)).dropna(subset=["seasonal_dep"])
        dry, wet = int((rows.seasonal_dep <= -20).sum()), int((rows.seasonal_dep >= 20).sum())
        st.markdown(f"In **{year}**, {dry} of {len(rows)} states had at least 20% less rain than normal and "
                    f"{wet} had at least 20% more.")
        table = rows.sort_values("seasonal_dep")[["state", "seasonal_dep", "worst_month_dep"]]
        st.dataframe(table, hide_index=True, height=300, column_config={
            "state": "State", "seasonal_dep": st.column_config.NumberColumn("Season", format="%+.0f%%"),
            "worst_month_dep": st.column_config.NumberColumn("Driest month", format="%+.0f%%")})
    with left:
        st.altair_chart(charts.rain_map(rows, p), width="stretch")
        st.caption("June-September rain against the 1961-2010 normal. Tiles are schematic, not boundaries.")

    st.subheader("Rainfall history")
    a, b = st.columns([2, 3], gap="large")
    region = a.selectbox("Region", [ALL_INDIA, *get("/meta/states")])
    start = b.slider("From year", 1901, 2015, 1960)
    if region == ALL_INDIA:
        df = national_rain().rename(columns={"mean_departure_pct": "departure_pct"})
        tip = [alt.Tooltip("states_deficient:Q", title="States deficient"), alt.Tooltip("states:Q", title="States")]
    else:
        df = pd.DataFrame(get("/dashboard/rainfall", state=region)).rename(columns={"monsoon_departure_pct": "departure_pct"})
        tip = [alt.Tooltip("monsoon_rain_mm:Q", format=",.0f", title="Rain (mm)"),
               alt.Tooltip("monsoon_normal_mm:Q", format=",.0f", title="Normal (mm)"),
               alt.Tooltip("imd_category:N", title="IMD category"), alt.Tooltip("rain_source:N", title="Source")]
    df = df[df.year >= start].dropna(subset=["departure_pct"])
    if df.empty:
        st.info(f"No rainfall data for {region} from {start} on.")
        return
    tip = [alt.Tooltip("year:O", title="Year"), alt.Tooltip("departure_pct:Q", format="+.1f", title="Departure %"), *tip]
    st.altair_chart(charts.departure_bars(df, tip, p), width="stretch")
    st.caption("2020 is missing in the source. From 2018 on, state values are calibrated from IMD's daily file and are "
               "less certain than the official 1901-2017 series.")
    with st.expander("Show as table"):
        st.dataframe(df, hide_index=True)


# ------------------------------------------------------------------ drought risk
def drought() -> None:
    """Risk map for one year and a what-if tool for a hypothetical monsoon."""
    p = palette()
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Drought risk by state")
        year = year_picker("risk_year")
        risk = pd.DataFrame(get("/drought-risk", year=year))
        st.altair_chart(charts.risk_map(risk, p), width="stretch")
        st.caption("Score from 0 to 100, from the season's rain, its driest month and how much the state's yields usually "
                   "depend on rain. Tiles are schematic, not boundaries.")
    with right:
        st.subheader("Try a monsoon")
        _scenario()

    st.subheader(f"All states, {year}")
    table = risk.sort_values("risk_score", ascending=False)[
        ["state", "risk_score", "risk_band", "seasonal_dep", "worst_month_dep", "sensitivity"]]
    st.dataframe(table, hide_index=True, column_config={
        "state": "State", "risk_band": "Band",
        "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f"),
        "seasonal_dep": st.column_config.NumberColumn("Season", format="%+.0f%%"),
        "worst_month_dep": st.column_config.NumberColumn("Driest month", format="%+.0f%%"),
        "sensitivity": st.column_config.NumberColumn(
            "Rain sensitivity", format="%.2f", help="Rank correlation (-1 to 1) of yield with rain in past years.")})
    st.info("On 2015-2022 this score picked out yield-loss years about as well as plain rainfall departure "
            "(AUC 0.57 against 0.58). Use it because it is easy to explain, not because it is more accurate.",
            icon=":material/info:")


def _scenario() -> None:
    states = get("/meta/states")
    state = st.selectbox("State", states, index=default_index(states, "Karnataka"),
                         help="Sets how strongly yields there usually follow the rain.")
    season = st.slider("Season rain vs normal", -80, 60, -25, format="%d%%")
    driest = st.slider("Driest month vs normal", -100, 60, -50, format="%d%%")
    if driest > season:   # the driest month can never beat the season's average
        st.warning(f"The driest month cannot be wetter than the season as a whole, so {season}% is used for both.")
        driest = season
    code, body = call("POST", "/drought-risk/scenario",
                      json={"seasonal_dep": season, "worst_month_dep": driest, "state": state})
    if code != 200:
        st.error(error_text(code, body))
        return
    st.metric("Drought risk", f"{body['risk_score']:.0f} / 100", body["risk_band"].capitalize(),
              delta_color="off", delta_arrow="off")
    with st.expander("Why this score"):
        st.write("How well each input fits the model's terms, from 0 (not at all) to 1 (fully):")
        st.dataframe(pd.DataFrame([(name.replace("_", " ").capitalize(), term.replace("_", " "), value)
                                   for name, terms in body["memberships"].items() for term, value in terms.items() if value],
                                  columns=["Input", "Term", "Fit"]),
                     hide_index=True, column_config={"Fit": st.column_config.NumberColumn(format="%.2f")})


# ------------------------------------------------------------------ yield forecast
def forecast() -> None:
    """Forecast for one state, crop and year, with observed yields for context."""
    series = pd.DataFrame(get("/meta/series"))
    a, b, c = st.columns(3)
    states = sorted(series.state.unique())
    state = a.selectbox("State", states, index=default_index(states, "Punjab"))
    crops = sorted(series[series.state == state].crop)
    crop = b.selectbox("Crop", crops, index=default_index(crops, "Rice"))
    row = series[(series.state == state) & (series.crop == crop)].iloc[0]
    # A forecast needs 5 earlier yields, so the first few years of a series are left out.
    years = list(range(int(row.last_year) + CFG["forecast_horizon_years"], int(row.first_year) + 5, -1))
    year = c.selectbox("Crop year", years, format_func=lambda y: f"{y}-{(y + 1) % 100:02d}")

    departure = None
    if st.toggle("Replace observed rain with my own"):
        departure = st.slider("Monsoon rain vs normal", -60, 60, -20, format="%d%%",
                              help="Applied to all four months from June to September.")
    code, body = call("POST", "/predict/yield",
                      json={"state": state, "crop": crop, "crop_year": year, "monsoon_dep_pct": departure})
    if code == 200:
        _forecast_numbers(body)
    else:
        st.warning(error_text(code, body))

    history = pd.DataFrame(get("/dashboard/yield-history", state=state, crop=crop))
    st.subheader(f"{crop} yield in {state}")
    st.altair_chart(charts.yield_line(history, body if code == 200 else None, palette()), width="stretch")
    st.caption("The bar through the forecast is this crop's average backtest error either way. It is a guide to typical "
               "misses, not a confidence interval.")


def _forecast_numbers(f: dict[str, Any]) -> None:
    def t_ha(value: float | None) -> str:
        return "Not known" if value is None else f"{value:.2f} t/ha"

    predicted, trend = f["predicted_yield_t_ha"], f["trend_yield_t_ha"]
    a, b, c, d = st.columns(4)
    a.metric("Forecast yield", t_ha(predicted), f"{100 * (predicted / trend - 1):+.1f}% vs trend")
    b.metric("Trend alone", t_ha(trend), help="Straight-line trend of the ten years before the forecast year.")
    c.metric("Year before", t_ha(f["last_year_yield_t_ha"]))
    d.metric("Actual yield", t_ha(f["actual_yield_t_ha"]), help="Published about two years after the season.")
    error = f"±{f['backtest_mape_pct']}%" if f["backtest_mape_pct"] is not None else "not measured"
    st.caption(f"{f['model']}. Rain {f['monsoon_dep_pct']:+.1f}% vs normal ({f['rain_source']}). "
               f"Typical error for {f['crop']}: {error}.")
    for note in f["notes"]:
        st.info(note, icon=":material/info:")


# ------------------------------------------------------------------ model accuracy
def accuracy() -> None:
    """Backtest error of every model next to the naive baselines."""
    st.subheader("How far off each model was, 2015-2022")
    m = pd.DataFrame(get("/dashboard/models")).sort_values("MAPE")
    m["kind"] = m.model.map(lambda s: "Used for forecasts" if "GA tuned" in s
                            else "Naive baselines" if s.startswith("Naive") else "Other models")
    st.altair_chart(charts.model_bars(m, palette()), width="stretch")
    st.markdown("Every year was forecast using earlier years only. All models land within about two points of simply "
                "repeating last year's yield, and adding rainfall gives **no statistically significant gain** at state "
                "level. The full analysis is in `docs/MODELING.md`.")
    st.dataframe(m.drop(columns="kind"), hide_index=True, column_config={
        "model": "Model", "MAE": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f"),
        "RMSE": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f"),
        "MAPE": st.column_config.NumberColumn("MAPE (%)", format="%.1f"),
        "MdAPE": st.column_config.NumberColumn("Median error (%)", format="%.1f"),
        "Area-WAPE": st.column_config.NumberColumn("Area-weighted error (%)", format="%.1f")})


# ------------------------------------------------------------------ ask the data
def _use_example() -> None:
    if st.session_state.example:
        st.session_state.question = st.session_state.example


def ask() -> None:
    """Plain-English question -> validated SQL -> answer. The answer stays on screen until the next question."""
    st.subheader("Ask a question about the data")
    st.write("Covers rainfall, crop yields, drought risk and inflation. A language model writes one read-only SQL query, "
             "which is checked before it runs and always shown with the answer.")
    st.pills("Examples", EXAMPLES, key="example", on_change=_use_example)
    with st.form("ask", border=False):
        question = st.text_input("Question", key="question", max_chars=500)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and not question.strip():
        st.warning("Type a question first.")
    elif submitted:
        with st.spinner("Writing and checking the query"):
            st.session_state.answer = call("POST", "/ask", json={"question": question})
    if "answer" in st.session_state:
        _show_answer(*st.session_state.answer)


def _show_answer(code: int, body: dict[str, Any]) -> None:
    if code == 503:   # no LLM key configured
        st.warning(f"{error_text(code, body)}  \nSetup steps: docs/HOW_TO_RUN.md, section 5b.")
        return
    if code != 200:
        st.error(error_text(code, body))
        return
    for warning in body["warnings"]:
        st.warning(warning)
    st.caption(body["question"])
    (st.success if body["status"] == "ok" else st.warning)(body["answer"])
    if body["rows"]:
        st.dataframe(pd.DataFrame(body["rows"], columns=body["columns"]), hide_index=True)
        if body["truncated"]:
            st.caption("Only the first rows are shown: the result reached the row limit.")
    if body["sql"]:
        with st.expander("SQL that ran" if body["status"] == "ok" else "SQL that was written", expanded=True):
            st.code(body["sql"], language="sql", wrap_lines=True)


# ------------------------------------------------------------------ system health
def health() -> None:
    """Latest monitoring run: data age, quality checks, drift and forecast error."""
    code, m = call("GET", "/monitoring/summary")
    if code == 404:   # expected on a fresh install
        st.info(error_text(code, m))
        return
    if code != 200:
        st.error(error_text(code, m))
        return
    st.subheader(f"Monitoring on {m['as_of']}")
    status_badge(m["status"])
    for col, (name, status) in zip(st.columns(len(m["sections"])), m["sections"].items(), strict=True):
        with col.container(border=True):
            st.markdown(f"**{name.replace('_', ' ').capitalize()}**")
            status_badge(status)

    live = f"{m['live_pairs']} scored so far, average error {m['live_mape']}%" if m["live_mape"] is not None \
        else "none scored yet, because the yields are not published"
    details = [("Sources past their age limit", ", ".join(m["stale_sources"]) or "None"),
               (f"Unusual rainfall inputs for {m['next_season']}", ", ".join(m["unusual_rain_features"]) or "None"),
               ("Shifted yield-history inputs", ", ".join(m["drifted_history_features"]) or "None"),
               ("Failed data-quality checks", ", ".join(m["data_quality_failures"]) or "None"),
               ("Backtest error", f"{m['backtest_mape']}% (MAPE, 2015-2022)"),
               (f"Error in {m['latest_backtest_year']} vs the backtest average", f"{m['latest_year_mape_ratio']}x"),
               ("Forecasts logged for later scoring", f"{m['forecasts_logged_total']}; {live}")]
    st.dataframe(pd.DataFrame(details, columns=["Check", "Result"]), hide_index=True)
    st.caption("Written by the weekly refresh. Full report: docs/results/monitoring_report.md.")
