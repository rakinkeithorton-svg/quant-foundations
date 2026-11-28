"""Plotting: draws what it is given, computes nothing.

Keeping maths out of this file means the charts can never disagree with the
summary table: both read the same arrays from metrics.py.

Colour: one validated categorical palette (colour-blind checked).
Each line also carries a direct label, so no meaning rides on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    NullLocator,
    PercentFormatter,
)

from .metrics import DrawdownEpisode

# Chart chrome and ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, in fixed order
BLUE = "#2a78d6"    # price
ORANGE = "#eb6834"  # shorter volatility window
AQUA = "#1baf7a"    # longer volatility window
RED = "#e34948"     # drawdown
VOL_COLOURS = [ORANGE, AQUA, "#eda100", "#e87ba4"]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)


def _label_line_ends(fig, ax: plt.Axes, ends: list[tuple[str, pd.Timestamp, float]],
                     min_gap_pts: float = 12.0) -> None:
    """Direct-label the right end of each line, pushing labels apart if they collide."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    height_pts = ax.get_window_extent().height * 72.0 / fig.dpi
    pts_per_unit = height_pts / (hi - lo)

    ends = sorted(ends, key=lambda e: e[2])
    offsets: list[float] = []
    prev_pos: float | None = None
    for _, _, y in ends:
        pos = y * pts_per_unit
        if prev_pos is not None and pos - prev_pos < min_gap_pts:
            pos = prev_pos + min_gap_pts
        offsets.append(pos - y * pts_per_unit)
        prev_pos = pos

    for (text, x, y), dy in zip(ends, offsets):
        ax.annotate(text, xy=(x, y), xytext=(6, dy), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK_2, annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))


def _panel_title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11, color=INK_2, fontweight="bold", pad=8)


def build_dashboard(
    ticker: str,
    wealth: pd.Series,
    vols: dict[int, pd.Series],
    long_run_vol: float,
    drawdown: pd.Series,
    episode: DrawdownEpisode,
    headline: str,
    footer: str,
) -> Figure:
    """Build the three-panel figure and RETURN it.

    Nothing is saved or shown here. The caller decides: plt.show() for a live
    window, save_figure() for a file, or both. (This is the point of the split:
    drawing and output are separate jobs.)
    """
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 2], "hspace": 0.34},
    )
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.85, bottom=0.11)
    ax1, ax2, ax3 = axes
    for ax in axes:
        _style(ax)

    # Header
    fig.text(0.07, 0.955, f"{ticker}: returns, volatility and drawdown",
             fontsize=17, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.07, 0.915, headline, fontsize=10.5, color=INK_2, ha="left", va="center")

    # Panel 1: growth of $1 (log axis so equal % moves look equal)
    _panel_title(ax1, "Growth of $1 invested on day one (log scale)")
    ax1.plot(wealth.index, wealth.values, color=BLUE, linewidth=1.6)
    ax1.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax1.set_yscale("log")
    ax1.yaxis.set_major_locator(
        LogLocator(base=10, subs=(1, 1.2, 1.5, 2, 3, 4, 5, 6, 8), numticks=30))
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax1.annotate(f"${wealth.iloc[-1]:.2f}", xy=(wealth.index[-1], wealth.iloc[-1]),
                 xytext=(6, 0), textcoords="offset points", va="center",
                 fontsize=9.5, color=INK_2, annotation_clip=False)

    # Panel 2: rolling annualised volatility
    _panel_title(ax2, "Rolling annualised volatility")
    ends = []
    for colour, (window, series) in zip(VOL_COLOURS, sorted(vols.items())):
        ax2.plot(series.index, series.values, color=colour, linewidth=1.5,
                 label=f"{window}-day")
        valid = series.dropna()
        if len(valid):
            ends.append((f"{window}d", valid.index[-1], float(valid.iloc[-1])))
    ax2.axhline(long_run_vol, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                label=f"full-sample {long_run_vol:.0%}")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(bottom=0)
    _label_line_ends(fig, ax2, ends)
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(vols) + 1,
               frameon=False, fontsize=9, labelcolor=INK_2, handlelength=1.6)

    # Panel 3: drawdown (underwater plot)
    _panel_title(ax3, "Drawdown from running peak")
    ax3.fill_between(drawdown.index, drawdown.values, 0, color=RED, alpha=0.22, linewidth=0)
    ax3.plot(drawdown.index, drawdown.values, color=RED, linewidth=1.3)
    ax3.axhline(0, color=AXIS, linewidth=0.8)
    ax3.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax3.set_ylim(min(drawdown.min() * 1.15, -0.02), 0.0)

    if episode.depth < 0:
        ax3.scatter([episode.trough_date], [episode.depth], s=40, color=RED,
                    edgecolor=SURFACE, linewidth=1.5, zorder=4)
        recov = (f"recovered {episode.recovery_date:%b %Y}"
                 if episode.recovery_date is not None else "not yet recovered")
        # Note sits in the panel-title row (like panel 2's legend), clear of the data
        ax3.text(1.0, 1.02,
                 f"Max drawdown {episode.depth:.1%}: peak {episode.peak_date:%b %Y}, "
                 f"trough {episode.trough_date:%b %Y}, {recov}",
                 transform=ax3.transAxes, ha="right", va="bottom",
                 fontsize=9, color=INK_2)

    # Shared time axis
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax3.xaxis.set_major_locator(locator)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax3.margins(x=0.01)

    fig.text(0.07, 0.03, footer, fontsize=8.5, color=INK_2, ha="left", va="center",
             linespacing=1.6)

    return fig


def save_figure(fig: Figure, out_path: Path) -> Path:
    """Optional: write a figure to disk (only used when the user asks with --save)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    return out_path
