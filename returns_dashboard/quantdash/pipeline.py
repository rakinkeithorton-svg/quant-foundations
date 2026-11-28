"""Pipeline: wires data -> metrics -> plots. The only module that knows all three.

Default behaviour: compute, print the summary, and OPEN the charts in a window.
Files are written only if cfg.save is True.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from . import metrics
from .config import Config
from .data import load_prices
from .plots import build_dashboard, save_figure

logger = logging.getLogger(__name__)


def _safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker)


def _footer(cfg: Config) -> str:
    method = ("Volatility = std of daily log returns x sqrt(%d).  "
              "Drawdown measured from the running peak of adjusted close."
              % cfg.trading_days)
    if cfg.source == "synthetic":
        source = ("SYNTHETIC DATA: simulated by geometric Brownian motion with a stress "
                  "regime. Not market prices.")
    elif cfg.source == "yfinance":
        source = "Source: Yahoo Finance via yfinance, split/dividend-adjusted close."
    else:
        source = f"Source: {cfg.csv_path}"
    return f"{source}\n{method}"


def make_figure(cfg: Config, prices: pd.DataFrame, summary: pd.DataFrame, ticker: str) -> Figure:
    """Compute everything one ticker's dashboard needs, and build its figure."""
    p = prices[ticker]
    row = summary.loc[ticker]
    logret = metrics.log_returns(p)
    vols = {w: metrics.rolling_volatility(logret, w, cfg.trading_days)
            for w in cfg.vol_windows}

    headline = (f"CAGR {row['cagr']:.1%}   |   Volatility {row['ann_vol']:.1%}   |   "
                f"Sharpe {row['sharpe']:.2f}   |   Max drawdown {row['max_drawdown']:.1%}   |   "
                f"{row['start']} to {row['end']}")

    return build_dashboard(
        ticker=ticker,
        wealth=metrics.wealth_index(p),
        vols=vols,
        long_run_vol=float(row["ann_vol"]),
        drawdown=metrics.drawdown_series(p),
        episode=metrics.worst_drawdown(p),
        headline=headline,
        footer=_footer(cfg),
    )


def run(cfg: Config, on_summary: Callable[[pd.DataFrame], None] | None = None) -> pd.DataFrame:
    """Load data, compute metrics, draw one dashboard per ticker.

    cfg.show    -> open the charts in interactive windows (blocks until closed)
    cfg.save    -> also write PNGs and summary.csv into cfg.output_dir
    on_summary  -> optional callback given the summary table BEFORE windows open
                   (plt.show() blocks, so anything printed after it would wait)
    """
    prices = load_prices(cfg)

    if len(prices) <= max(cfg.vol_windows):
        raise ValueError(
            f"Only {len(prices)} rows but the longest volatility window is "
            f"{max(cfg.vol_windows)}"
        )

    summary = metrics.summary_table(prices, cfg.trading_days, cfg.risk_free_rate)
    if on_summary is not None:
        on_summary(summary)

    out_dir = Path(cfg.output_dir)
    if cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_dir / "summary.csv", index_label="ticker")

    figures = []
    for ticker in prices.columns:
        fig = make_figure(cfg, prices, summary, ticker)
        if cfg.save:
            path = save_figure(fig, out_dir / f"dashboard_{_safe_name(ticker)}.png")
            logger.info("Saved %s", path)
        figures.append(fig)

    if cfg.show:
        plt.show()                       # one window per ticker; blocks until closed
    for fig in figures:
        plt.close(fig)                   # release memory either way

    return summary
