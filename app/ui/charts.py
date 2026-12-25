"""Charts used by the dashboard pages. Each function takes data and a palette and returns something to draw."""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd

from app.ui.theme import Palette, rain_color

STRIPE_LIMIT_PCT = 25      # all-India mean departures run from about -24 % to +30 %
MAP_LIMIT_PCT = 60         # single states swing further; +/-60 % is IMD's "large" deficit / excess

# Tile map: state -> (label, column, row). A schematic layout that keeps neighbours close, with every state
# the same size, so small states stay readable. It is not a boundary map and implies no borders.
STATE_TILES: dict[str, tuple[str, int, int]] = {
    "Jammu and Kashmir": ("JK", 2, 0), "Ladakh": ("LA", 3, 0),
    "Punjab": ("PB", 2, 1), "Chandigarh": ("CH", 3, 1), "Himachal Pradesh": ("HP", 4, 1),
    "Haryana": ("HR", 2, 2), "Delhi": ("DL", 3, 2), "Uttarakhand": ("UK", 4, 2), "Arunachal Pradesh": ("AR", 8, 2),
    "Rajasthan": ("RJ", 2, 3), "Uttar Pradesh": ("UP", 3, 3), "Bihar": ("BR", 4, 3), "Sikkim": ("SK", 5, 3),
    "Assam": ("AS", 7, 3), "Nagaland": ("NL", 8, 3),
    "Gujarat": ("GJ", 1, 4), "Madhya Pradesh": ("MP", 2, 4), "Chhattisgarh": ("CG", 3, 4), "Jharkhand": ("JH", 4, 4),
    "West Bengal": ("WB", 5, 4), "Meghalaya": ("ML", 7, 4), "Manipur": ("MN", 8, 4),
    "Dadra and Nagar Haveli and Daman and Diu": ("DD", 1, 5), "Maharashtra": ("MH", 2, 5), "Telangana": ("TG", 3, 5),
    "Odisha": ("OD", 4, 5), "Tripura": ("TR", 7, 5), "Mizoram": ("MZ", 8, 5),
    "Goa": ("GA", 1, 6), "Karnataka": ("KA", 2, 6), "Andhra Pradesh": ("AP", 3, 6), "Puducherry": ("PY", 4, 6),
    "Lakshadweep": ("LD", 0, 7), "Kerala": ("KL", 2, 7), "Tamil Nadu": ("TN", 3, 7),
    "Andaman and Nicobar Islands": ("AN", 6, 7),
}


def rain_stripes(national: pd.DataFrame, p: Palette) -> str:
    """One stripe per monsoon since 1901, as HTML. A year without data is left grey rather than guessed."""
    cells = []
    for r in national.sort_values("year").itertuples():
        if pd.isna(r.mean_departure_pct):
            color, tip = p.neutral, f"{r.year}: no data"
        else:
            color, tip = rain_color(r.mean_departure_pct, STRIPE_LIMIT_PCT, p), f"{r.year}: {r.mean_departure_pct:+.1f}%"
        cells.append(f'<i style="background:{color}" title="{escape(tip)}"></i>')
    first, last = int(national.year.min()), int(national.year.max())
    label = f"Monsoon rainfall departure from normal for each year from {first} to {last}. Brown is drier, blue is wetter."
    return (f'<div class="stripes" role="img" aria-label="{label}">{"".join(cells)}</div>'
            f'<div class="stripes-axis"><span>{first}</span><span class="mid">One stripe per monsoon: brown is drier than '
            f"normal, blue is wetter, grey has no data</span><span>{last}</span></div>")


def _tiles(df: pd.DataFrame) -> pd.DataFrame:
    """All 36 tiles joined to ``df`` on state; tiles missing from ``df`` keep empty values."""
    grid = pd.DataFrame([(s, *t) for s, t in STATE_TILES.items()], columns=["state", "code", "col", "row"])
    out = grid.merge(df, on="state", how="left")
    out["has_data"] = out["seasonal_dep"].notna()
    out["shade"] = out["seasonal_dep"].fillna(0)   # Vega treats an empty number as invalid and ignores the grey fill
    return out


def _tile_layers(tiles: pd.DataFrame, fill: alt.Color, text: alt.Color, tooltip: list, value: str) -> alt.LayerChart:
    """Square tiles with the state code and its value underneath."""
    base = alt.Chart(tiles).encode(
        x=alt.X("col:O", axis=None, scale=alt.Scale(domain=list(range(9)), paddingInner=0.06)),
        y=alt.Y("row:O", axis=None, scale=alt.Scale(domain=list(range(8)), paddingInner=0.06)), tooltip=tooltip)
    code = base.mark_text(dy=-7, fontSize=13, fontWeight=600).encode(text="code:N", color=text)
    number = base.mark_text(dy=9, fontSize=11).encode(text=alt.Text(value), color=text)
    return (base.mark_rect(cornerRadius=5).encode(color=fill) + code + number).properties(height=430)


def _map_tooltip() -> list:
    return [alt.Tooltip("state:N", title="State"),
            alt.Tooltip("seasonal_dep:Q", format="+.1f", title="Season departure %"),
            alt.Tooltip("worst_month_dep:Q", format="+.1f", title="Driest month %"),
            alt.Tooltip("risk_score:Q", format=".0f", title="Drought risk (0-100)"),
            alt.Tooltip("risk_band:N", title="Risk band")]


def rain_map(df: pd.DataFrame, p: Palette) -> alt.LayerChart:
    """Tile map of each state's monsoon departure from normal."""
    tiles = _tiles(df)
    tiles["label"] = tiles.seasonal_dep.map(lambda v: "no data" if pd.isna(v) else f"{v:+.0f}%")
    scale = alt.Scale(domain=[-MAP_LIMIT_PCT, 0, MAP_LIMIT_PCT], range=[p.dry_deep, p.middle, p.wet_deep], clamp=True,
                      interpolate="rgb")   # the default Lab blend turns the dry side olive
    legend = alt.Legend(title="Departure from normal (%)", orient="top", gradientLength=260)
    return _tile_layers(
        tiles, alt.condition("datum.has_data", alt.Color("shade:Q", scale=scale, legend=legend), alt.value(p.neutral)),
        alt.condition(f"abs(datum.seasonal_dep) > {MAP_LIMIT_PCT * 0.55}", alt.value(p.on_deep), alt.value(p.ink)),
        _map_tooltip(), "label:N")


def risk_map(df: pd.DataFrame, p: Palette) -> alt.LayerChart:
    """Tile map of each state's drought-risk band, with the 0-100 score on the tile."""
    tiles = _tiles(df)
    tiles["label"] = tiles.risk_score.map(lambda v: "no data" if pd.isna(v) else f"{v:.0f}")
    tiles["text_color"] = tiles.risk_band.map(p.risk_ink).fillna(p.ink)
    fill = alt.Color("risk_band:N", scale=alt.Scale(domain=list(p.risk), range=list(p.risk.values())),
                     legend=alt.Legend(title="Risk band", orient="top"))
    return _tile_layers(tiles, alt.condition("datum.has_data", fill, alt.value(p.neutral)),
                        alt.Color("text_color:N", scale=None), _map_tooltip(), "label:N")


def _every_year(*years: pd.Series) -> alt.Scale:
    """Year axis without holes in it, so a missing year (2020 rain) shows as a gap instead of closing up."""
    found = pd.concat(years)
    return alt.Scale(domain=list(range(int(found.min()), int(found.max()) + 1)))


def departure_bars(df: pd.DataFrame, tooltip: list, p: Palette) -> alt.LayerChart:
    """Rainfall departure by year: bars above and below a zero line."""
    df = df.assign(sign=df.departure_pct.ge(0).map({True: "Wetter than normal", False: "Drier than normal"}))
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("year:O", title=None, scale=_every_year(df.year),
                axis=alt.Axis(labelAngle=0, values=list(range(1900, 2031, 10)))),
        y=alt.Y("departure_pct:Q", title="Departure from normal (%)"),
        color=alt.Color("sign:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Drier than normal", "Wetter than normal"], range=[p.dry, p.wet])),
        tooltip=tooltip)
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=p.ink_soft).encode(y="y:Q")
    return (bars + zero).properties(height=300)


def model_bars(df: pd.DataFrame, p: Palette) -> alt.LayerChart:
    """Backtest error per model, with the served model highlighted and the naive baselines in grey."""
    kinds = {"Used for forecasts": p.crop, "Other models": p.wet, "Naive baselines": p.neutral}
    # An explicit order: sort="x" is ignored once the bars are layered with their labels.
    base = alt.Chart(df).encode(
        y=alt.Y("model:N", sort=df.sort_values("MAPE").model.tolist(), title=None,
                axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        x=alt.X("MAPE:Q", title="Average error, MAPE (%)", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("MAPE:Q", format=".2f"),
                 alt.Tooltip("MdAPE:Q", format=".2f", title="Median error (%)"),
                 alt.Tooltip("MAE:Q", format=".3f", title="MAE (t/ha)")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=list(kinds), range=list(kinds.values())),
                        legend=alt.Legend(orient="top")))
    labels = base.mark_text(align="left", dx=5, color=p.ink).encode(text=alt.Text("MAPE:Q", format=".1f"))
    return (bars + labels).properties(height=38 * len(df))


def yield_line(history: pd.DataFrame, forecast: dict | None, p: Palette) -> alt.LayerChart:
    """Observed yield by year, plus the forecast with a bar for its typical backtest error."""
    kinds = alt.Scale(domain=["Observed yield", "Forecast"], range=[p.crop, p.forecast])
    last = pd.Series([forecast["crop_year"]] if forecast else [], dtype=int)
    x = alt.X("crop_year:O", title=None, scale=_every_year(history.crop_year, last),
              axis=alt.Axis(labelAngle=0, labelOverlap=True))
    y = alt.Y("yield_t_ha:Q", title="Yield (t/ha)", scale=alt.Scale(zero=False))
    color = alt.Color("kind:N", title=None, scale=kinds, legend=alt.Legend(orient="top"))
    tip = [alt.Tooltip("kind:N", title="Series"), alt.Tooltip("crop_year:O", title="Crop year"),
           alt.Tooltip("yield_t_ha:Q", format=".2f", title="Yield (t/ha)")]
    layers = [alt.Chart(history.assign(kind="Observed yield")).mark_line(
        strokeWidth=2, point=alt.OverlayMarkDef(size=45, filled=True)).encode(x=x, y=y, color=color, tooltip=tip)]
    if forecast:
        value, mape = forecast["predicted_yield_t_ha"], forecast["backtest_mape_pct"]
        point = pd.DataFrame([{"crop_year": forecast["crop_year"], "yield_t_ha": value, "kind": "Forecast"}])
        if mape is not None:
            point["low"], point["high"] = value * (1 - mape / 100), value * (1 + mape / 100)
            layers.append(alt.Chart(point).mark_rule(strokeWidth=2).encode(
                x=x, y=alt.Y("low:Q", title="Yield (t/ha)"), y2="high:Q", color=color))
        layers.append(alt.Chart(point).mark_point(shape="diamond", size=170, filled=True, opacity=1).encode(
            x=x, y=y, color=color, tooltip=tip))
    return alt.layer(*layers).properties(height=320)
