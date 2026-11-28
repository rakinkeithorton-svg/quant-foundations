"""Plotting: draws what it is given, computes no statistics, saves nothing.

Two figures:
  build_dashboard  price + signal / equity curves (incl. the INVALID lookahead
                   curve) / drawdown
  build_heatmap    net Sharpe for every (fast, slow) pair + the out-of-sample test

Colour is never the only carrier of meaning: every line is directly labelled
and the invalid curve is also dashed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator, PercentFormatter

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f1f0eb"

BLUE = "#2a78d6"     # the strategy (honest)
ORANGE = "#eb6834"   # the INVALID lookahead curve
AQUA = "#1baf7a"     # fast moving average
BENCH_GREY = "#7a7973"  # buy & hold benchmark


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)


def _panel_title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11, color=INK_2, fontweight="bold", pad=8)


def _log_axis(ax: plt.Axes, fmt) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(
        LogLocator(base=10, subs=(1, 1.2, 1.5, 2, 3, 4, 5, 6, 8), numticks=30))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))


def _label_line_ends(ax: plt.Axes, ends: list[tuple[str, pd.Timestamp, float]],
                     min_gap_pts: float = 12.0) -> None:
    """Direct-label line ends, pushing labels apart when they would collide.
    Works for linear and log axes; call AFTER limits are final."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    is_log = ax.get_yscale() == "log"
    tf = np.log if is_log else (lambda v: v)
    span = tf(hi) - tf(lo)
    height_pts = ax.get_position().height * ax.figure.get_figheight() * 72.0

    ends = sorted(ends, key=lambda e: e[2])
    prev: float | None = None
    for text, x, y in ends:
        pos = (tf(y) - tf(lo)) / span * height_pts
        shifted = pos if prev is None or pos - prev >= min_gap_pts else prev + min_gap_pts
        ax.annotate(text, xy=(x, y), xytext=(6, shifted - pos), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK_2, annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
        prev = shifted


def build_dashboard(
    ticker: str, fast: int, slow: int, prices: pd.Series, fast_ma: pd.Series,
    slow_ma: pd.Series, position: pd.Series, equities: dict[str, pd.Series],
    headline: str, footer: str,
) -> Figure:
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 3, 2], "hspace": 0.36},
    )
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.86, bottom=0.11)
    ax1, ax2, ax3 = axes
    for ax in axes:
        _style(ax)

    fig.text(0.07, 0.955, f"{ticker}: {fast}/{slow} moving-average crossover backtest",
             fontsize=17, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.07, 0.917, headline, fontsize=10, color=INK_2, ha="left", va="center")

    # Panel 1: price, averages, and when we are invested
    _panel_title(ax1, "Price, moving averages and position")
    ax1.plot(prices.index, prices.values, color=MUTED, linewidth=1.0)
    ax1.plot(fast_ma.index, fast_ma.values, color=AQUA, linewidth=1.5)
    ax1.plot(slow_ma.index, slow_ma.values, color=INK_2, linewidth=1.5)
    ax1.fill_between(position.index, 0, 1, where=(position > 0),
                     transform=ax1.get_xaxis_transform(), color=BLUE, alpha=0.09, linewidth=0)
    ax1.fill_between(position.index, 0, 1, where=(position < 0),
                     transform=ax1.get_xaxis_transform(), color=ORANGE, alpha=0.09, linewidth=0)
    _log_axis(ax1, lambda v, _: f"{v:g}")
    ends = []
    for label, series in ((f"{fast}d", fast_ma), (f"{slow}d", slow_ma)):
        valid = series.dropna()
        if len(valid):
            ends.append((label, valid.index[-1], float(valid.iloc[-1])))
    _label_line_ends(ax1, ends)
    handles = [
        plt.Line2D([], [], color=MUTED, lw=1.2, label="Price"),
        plt.Line2D([], [], color=AQUA, lw=1.6, label=f"{fast}-day average"),
        plt.Line2D([], [], color=INK_2, lw=1.6, label=f"{slow}-day average"),
        Patch(facecolor=BLUE, alpha=0.25, label="Long"),
    ]
    if (position < 0).any():
        handles.append(Patch(facecolor=ORANGE, alpha=0.25, label="Short"))
    ax1.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
               ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK_2)

    # Panel 2: growth of $1
    _panel_title(ax2, "Growth of $1, after costs (log scale)")
    styles = {
        "Buy & hold": dict(color=BENCH_GREY, lw=1.5, ls="-"),
        "Strategy (net)": dict(color=BLUE, lw=2.0, ls="-"),
        "LOOKAHEAD (INVALID)": dict(color=ORANGE, lw=1.5, ls=(0, (5, 3))),
    }
    short = {"Buy & hold": "Buy & hold", "Strategy (net)": "Strategy",
             "LOOKAHEAD (INVALID)": "Lookahead"}
    ends, legend_handles = [], []
    for name, eq in equities.items():
        st = styles[name]
        ax2.plot(eq.index, eq.values, color=st["color"], linewidth=st["lw"], linestyle=st["ls"])
        ends.append((f"{short[name]} {eq.iloc[-1]:.1f}x", eq.index[-1], float(eq.iloc[-1])))
        legend_handles.append(plt.Line2D([], [], color=st["color"], lw=st["lw"], ls=st["ls"],
                                         label=name))
    ax2.axhline(1.0, color=AXIS, linewidth=0.8, linestyle=(0, (4, 3)))
    _log_axis(ax2, lambda v, _: f"${v:g}")
    _label_line_ends(ax2, ends)
    ax2.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_2)

    # Panel 3: drawdowns
    _panel_title(ax3, "Drawdown from running peak")
    bench_dd = equities["Buy & hold"] / equities["Buy & hold"].cummax() - 1.0
    strat_dd = equities["Strategy (net)"] / equities["Strategy (net)"].cummax() - 1.0
    ax3.fill_between(strat_dd.index, strat_dd.values, 0, color=BLUE, alpha=0.20, linewidth=0)
    ax3.plot(bench_dd.index, bench_dd.values, color=BENCH_GREY, linewidth=1.3)
    ax3.plot(strat_dd.index, strat_dd.values, color=BLUE, linewidth=1.5)
    ax3.axhline(0, color=AXIS, linewidth=0.8)
    ax3.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax3.set_ylim(min(bench_dd.min(), strat_dd.min()) * 1.1, 0.0)
    _label_line_ends(ax3, [("Strategy", strat_dd.index[-1], float(strat_dd.iloc[-1])),
                           ("Buy & hold", bench_dd.index[-1], float(bench_dd.iloc[-1]))])
    ax3.legend(handles=[plt.Line2D([], [], color=BLUE, lw=1.6, label="Strategy (net)"),
                        plt.Line2D([], [], color=BENCH_GREY, lw=1.6, label="Buy & hold")],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK_2)

    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax3.xaxis.set_major_locator(locator)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax3.margins(x=0.01)

    fig.text(0.07, 0.03, footer, fontsize=8.5, color=INK_2, ha="left", va="center",
             linespacing=1.6)
    return fig


def _make_hover_safe(image) -> None:
    """Hovering a heatmap cell makes matplotlib format its value for the toolbar.
    If that ever fails (it has, see build_heatmap), show nothing instead of a traceback."""
    original = image.format_cursor_data

    def safe(data):
        try:
            return original(data)
        except (OverflowError, ValueError):
            return ""

    image.format_cursor_data = safe


def _draw_grid(ax: plt.Axes, grid: pd.DataFrame, cmap, norm, fast: int, slow: int,
               title: str, fmt: str = "{:.2f}") -> None:
    values = grid.to_numpy(dtype=float)
    ax.set_facecolor(SURFACE)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
    _make_hover_safe(image)
    ax.set_xticks(range(grid.shape[1]), [str(c) for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [str(i) for i in grid.index])
    ax.set_xlabel("Slow window (days)", color=INK_2, fontsize=10)
    ax.tick_params(colors=INK_2, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK_2, fontweight="bold", pad=10)

    lo, hi = norm.vmin, norm.vmax
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                dark = (abs(v) > 0.6 * max(abs(lo), abs(hi))) if lo < 0 else (v > 0.6 * hi)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=10,
                        color="white" if dark else INK)
    if fast in grid.index and slow in grid.columns:      # outline the chosen pair
        i, j = list(grid.index).index(fast), list(grid.columns).index(slow)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2.2))


def build_heatmap(grid: pd.DataFrame, biased_grid: pd.DataFrame, fast: int, slow: int,
                  oos: dict, ticker: str, cost_bps: float) -> Figure:
    """Left: honest net Sharpe by (fast, slow), diverging around zero (blue = positive,
    orange = negative). Right: how much Sharpe the lookahead bug adds, in the same cells."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.8))
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.17, wspace=0.18)

    # Pad the scale by 5%: TwoSlopeNorm.inverse() returns +/-inf just past its limits, and
    # matplotlib's hover tooltip probes one colour step beyond the hovered value, so a cell
    # sitting EXACTLY at vmax made the tooltip crash with OverflowError.
    vmax = max(float(np.nanmax(np.abs(grid.to_numpy(dtype=float)))), 0.1) * 1.05
    div = LinearSegmentedColormap.from_list("div", [ORANGE, NEUTRAL, BLUE])
    _draw_grid(ax1, grid, div, TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax), fast, slow,
               "Honest net Sharpe")
    ax1.set_ylabel("Fast window (days)", color=INK_2, fontsize=10)

    inflation = biased_grid - grid
    imax = max(float(np.nanmax(inflation.to_numpy(dtype=float))), 0.1)
    seq = LinearSegmentedColormap.from_list("seq", [NEUTRAL, ORANGE])
    _draw_grid(ax2, inflation, seq, plt.Normalize(vmin=0.0, vmax=imax), fast, slow,
               "Sharpe added by lookahead bias (INVALID minus honest)", fmt="{:+.2f}")

    fig.text(0.07, 0.945, f"{ticker}: robustness of the moving-average rule",
             fontsize=16, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.07, 0.905,
             f"After {cost_bps:g} bps costs. Outlined cell = your chosen {fast}/{slow}. "
             f"Blank = fast >= slow. Shorter windows leak more of today's price into the "
             f"signal, so lookahead lies more.",
             fontsize=10, color=INK_2, ha="left", va="center")

    rank = oos.get("oos_rank")
    rank_txt = (f"ranked #{rank} of {oos['n_candidates']} out of sample"
                if rank is not None else "out-of-sample rank undefined")
    fig.text(0.07, 0.835,
             f"Out-of-sample test: the best pair using only data before {oos['split_date']:%b %Y} "
             f"was {oos['best_fast']}/{oos['best_slow']}.",
             fontsize=10.5, color=INK, ha="left", va="center", fontweight="bold")
    fig.text(0.07, 0.800,
             f"Sharpe in-sample {oos['is_sharpe']:.2f}  ->  out-of-sample {oos['oos_sharpe']:.2f}  "
             f"({rank_txt}; buy & hold out-of-sample {oos['buy_hold_oos_sharpe']:.2f}).",
             fontsize=10, color=INK_2, ha="left", va="center")

    fig.text(0.07, 0.05,
             "A real edge looks like a broad region of similar values. One hot cell among "
             "many is what luck looks like.  Picking the best cell on the full sample and "
             "reporting it is data snooping.",
             fontsize=9, color=INK_2, ha="left", va="center")
    return fig


def save_figure(fig: Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    return out_path
