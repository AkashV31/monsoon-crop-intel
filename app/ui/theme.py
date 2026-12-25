"""Colours and page CSS for the dashboard.

Brown means dry and blue means wet everywhere, the usual convention for rainfall maps. Green is crop yield
and the interface accent. Each mode has its own steps, checked for contrast and colour-blind separation on
that mode's background. The Streamlit widget colours live in ``.streamlit/config.toml``.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class Palette:
    """Every colour the charts use, for one mode."""

    ink: str                    # main text on charts
    ink_soft: str               # axis text, captions
    neutral: str                # context marks (baselines), and tiles without data
    dry: str                    # below-normal rain
    wet: str                    # above-normal rain
    dry_deep: str               # end of the map scale, dry side
    middle: str                 # normal rain on the map scale
    wet_deep: str               # end of the map scale, wet side
    on_deep: str                # text on a dark tile
    crop: str                   # observed yield; the served model
    forecast: str               # the model's forecast
    risk: dict[str, str]        # band -> fill, one hue, ordered
    risk_ink: dict[str, str]    # band -> readable text on that fill


LIGHT = Palette(
    ink="#17302a", ink_soft="#55685f", neutral="#c3cdc8",
    dry="#b3621b", wet="#1f6fb8", dry_deep="#8f4a12", middle="#eef0ee", wet_deep="#12508c", on_deep="#ffffff",
    crop="#0a8a5a", forecast="#c2570c",
    risk={"low": "#e0a765", "moderate": "#c27a30", "high": "#8f4d12", "severe": "#56290a"},
    risk_ink={"low": "#17302a", "moderate": "#17302a", "high": "#ffffff", "severe": "#ffffff"})

DARK = Palette(
    ink="#e3ece8", ink_soft="#a3b5ad", neutral="#4d625b",
    dry="#cf7f35", wet="#4a96dc", dry_deep="#b8671f", middle="#33413d", wet_deep="#2f78c0", on_deep="#ffffff",
    crop="#1fa874", forecast="#e08a45",
    risk={"low": "#7a4a1f", "moderate": "#ab6a2c", "high": "#dd9a55", "severe": "#f7d3a6"},
    risk_ink={"low": "#ffffff", "moderate": "#ffffff", "high": "#17302a", "severe": "#17302a"})


def palette() -> Palette:
    """Palette for the mode the viewer is using (light until the browser has reported it)."""
    return DARK if st.context.theme.type == "dark" else LIGHT


def mix(a: str, b: str, t: float) -> str:
    """Blend two hex colours; ``t`` = 0 gives ``a`` and 1 gives ``b``."""
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb, strict=True))


def rain_color(departure_pct: float, limit: float, p: Palette) -> str:
    """Colour of a rainfall departure on the brown-to-blue scale, saturating at ``limit`` percent."""
    t = min(abs(departure_pct) / limit, 1.0)
    return mix(p.middle, p.dry_deep if departure_pct < 0 else p.wet_deep, t)


CSS = """
<style>
.block-container { padding-top: 4.5rem; max-width: 1240px; }
.mast h1 { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.2; margin: 0; padding: 0; }
.mast p { margin: .25rem 0 .9rem; opacity: .8; max-width: 72ch; }
.stripes { display: flex; height: 58px; border-radius: 6px; overflow: hidden; }
.stripes i { flex: 1 1 0; min-width: 0; }
.stripes i:hover { outline: 2px solid currentColor; outline-offset: -2px; }
.stripes-axis { display: flex; justify-content: space-between; font-size: .8rem; opacity: .8; margin: .3rem 0 .4rem;
                gap: 1rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricValue"] { font-size: 1.75rem; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) { .stripes-axis .mid { display: none; } .mast h1 { font-size: 1.35rem; } }
</style>
"""
