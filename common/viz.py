"""Shared matplotlib style for the EDA notebook and the static model charts in docs/figures.

The interactive dashboard has its own palette in ``app/ui/theme.py``.

Colours come from a validated reference palette (categorical slots are used in a
fixed order and never cycled; diverging = blue <-> red through a neutral grey;
sequential = one blue ramp). Keeping them here means every chart is consistent.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Categorical slots, fixed order (scatter/small-multiple forms: use at most the first three).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#c2c2c2"   # context / "other" marks

# Diverging: dry (red) <- grey -> wet (blue). Rain deficit reads warm, surplus reads cool.
DIVERGING = LinearSegmentedColormap.from_list(
    "dry_wet", ["#a3292a", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])


def apply() -> None:
    """Apply the project style to matplotlib globally."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 150, "figure.figsize": (9, 4.2),
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.labelcolor": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0,
    })


def titles(ax: plt.Axes, title: str, sub: str | None = None) -> None:
    """Left-aligned title with an optional secondary-ink subtitle (the chart's 'so what')."""
    ax.set_title(title, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def fig_titles(fig: plt.Figure, title: str, sub: str | None = None) -> float:
    """Figure-level title + subtitle for small-multiple grids, positioned in inches so it
    never collides regardless of figure height. Returns the top of the free area, to pass
    to ``fig.tight_layout(rect=(0, 0, 1, top))``."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 1 - 0.36 / h, sub, ha="left", va="top", color=INK_2, fontsize=9)
    return 1 - (0.65 if sub else 0.4) / h
