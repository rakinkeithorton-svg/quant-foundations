"""Pipeline: data -> signal -> backtests -> metrics -> robustness -> charts.

Four backtests are run on the SAME signal so the differences are the lessons:

    Buy & hold          benchmark: always invested (pays one entry cost)
    Strategy (net)      the honest result: lagged signal, costs charged
    Strategy (gross)    same, but with zero costs -> the gap is the cost drag
    LOOKAHEAD (INVALID) same, but today's signal earns today's return -> flattering fiction
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from . import metrics
from .backtest import run_backtest
from .config import Config
from .data import load_prices
from .plots import build_dashboard, build_heatmap, save_figure
from .sensitivity import in_out_of_sample, sharpe_grid
from .signals import crossover_signal, sma

logger = logging.getLogger(__name__)

HONEST = "Strategy (net)"
GROSS = "Strategy (gross)"
BIASED = "LOOKAHEAD (INVALID)"
BENCH = "Buy & hold"
COST_LEVELS_BPS = (0, 5, 10, 25, 50)


@dataclass
class Results:
    cfg: Config
    prices: pd.Series
    fast_ma: pd.Series
    slow_ma: pd.Series
    frames: dict[str, pd.DataFrame]
    table: pd.DataFrame
    cost_sharpes: pd.Series
    grid: pd.DataFrame
    biased_grid: pd.DataFrame
    oos: dict
    figures: list[Figure] = field(default_factory=list)


def compute(cfg: Config) -> Results:
    """All the numbers, no drawing and no output."""
    prices = load_prices(cfg)
    if len(prices) < 2 * cfg.slow:
        raise ValueError(
            f"Only {len(prices)} rows for a {cfg.slow}-day slow average; "
            f"need at least {2 * cfg.slow}"
        )
    long_short = cfg.mode == "long_short"
    td, rf = cfg.trading_days, cfg.risk_free_rate

    signal = crossover_signal(prices, cfg.fast, cfg.slow, long_short)
    always_on = pd.Series(1.0, index=prices.index)

    frames = {
        BENCH: run_backtest(prices, always_on, cfg.cost_bps, lag=1),
        HONEST: run_backtest(prices, signal, cfg.cost_bps, lag=cfg.lag),
        GROSS: run_backtest(prices, signal, 0.0, lag=cfg.lag),
        BIASED: run_backtest(prices, signal, cfg.cost_bps, lag=0),
    }
    table = metrics.compare_table(frames, rf, td)

    cost_sharpes = pd.Series(
        {bps: metrics.sharpe_ratio(
            run_backtest(prices, signal, float(bps), lag=cfg.lag)["net_ret"], rf, td)
         for bps in COST_LEVELS_BPS},
        name="net_sharpe",
    )
    cost_sharpes.index.name = "cost_bps"

    fasts = sorted(set(cfg.sweep_fast) | {cfg.fast})
    slows = sorted(set(cfg.sweep_slow) | {cfg.slow})
    grid = sharpe_grid(prices, fasts, slows, cfg.cost_bps, cfg.lag, long_short, rf, td)
    biased_grid = sharpe_grid(prices, fasts, slows, cfg.cost_bps, 0, long_short, rf, td)  # INVALID, for contrast
    oos = in_out_of_sample(prices, fasts, slows, cfg.train_fraction, cfg.cost_bps,
                           cfg.lag, long_short, rf, td)

    return Results(cfg, prices, sma(prices, cfg.fast), sma(prices, cfg.slow),
                   frames, table, cost_sharpes, grid, biased_grid, oos)


def _footer(cfg: Config) -> str:
    if cfg.source == "synthetic":
        what = ("random-walk prices: NO real edge exists" if cfg.synthetic_kind == "random"
                else "regime-switching prices: trends exist by construction")
        source = f"SYNTHETIC DATA ({what}). Not market prices."
    elif cfg.source == "yfinance":
        source = "Source: Yahoo Finance via yfinance, split/dividend-adjusted close."
    else:
        source = f"Source: {cfg.csv_path}"
    method = (f"Signal from close of day t, position held from t+{cfg.lag}. "
              f"Cost {cfg.cost_bps:g} bps x turnover. Sharpe = mean/std of daily net returns "
              f"x sqrt({cfg.trading_days}). Orange dashed = same rule WITH lookahead bias: "
              f"not achievable.")
    return f"{source}\n{method}"


def make_figures(res: Results) -> list[Figure]:
    cfg = res.cfg
    honest = res.table[HONEST]
    bench = res.table[BENCH]
    headline = (f"{cfg.fast}/{cfg.slow} {cfg.mode.replace('_', '-')}   |   "
                f"Net Sharpe {honest['sharpe']:.2f} (buy & hold {bench['sharpe']:.2f})   |   "
                f"CAGR {honest['cagr']:.1%} (B&H {bench['cagr']:.1%})   |   "
                f"Max drawdown {honest['max_drawdown']:.1%} (B&H {bench['max_drawdown']:.1%})")
    return [
        build_dashboard(
            ticker=cfg.ticker, fast=cfg.fast, slow=cfg.slow,
            prices=res.prices, fast_ma=res.fast_ma, slow_ma=res.slow_ma,
            position=res.frames[HONEST]["position"],
            equities={BENCH: res.frames[BENCH]["equity"],
                      HONEST: res.frames[HONEST]["equity"],
                      BIASED: res.frames[BIASED]["equity"]},
            headline=headline, footer=_footer(cfg),
        ),
        build_heatmap(res.grid, res.biased_grid, cfg.fast, cfg.slow, res.oos, cfg.ticker, cfg.cost_bps),
    ]


def run(cfg: Config, on_report: Callable[[Results], None] | None = None) -> Results:
    """Compute, report, then chart.

    on_report is called BEFORE windows open (plt.show() blocks until closed).
    cfg.show -> interactive windows;  cfg.save -> PNGs + CSVs into cfg.output_dir.
    """
    res = compute(cfg)
    if on_report is not None:
        on_report(res)

    res.figures = make_figures(res)
    if cfg.save:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        res.table.to_csv(out / "comparison.csv", index_label="metric")
        res.grid.to_csv(out / "sharpe_grid.csv")
        (res.biased_grid - res.grid).to_csv(out / "lookahead_inflation_grid.csv")
        res.frames[HONEST].to_csv(out / "backtest_daily.csv", index_label="date")
        for name, fig in zip(("dashboard", "sensitivity"), res.figures):
            logger.info("Saved %s", save_figure(fig, out / f"{name}_{cfg.ticker}.png"))

    if cfg.show:
        plt.show()
    for fig in res.figures:
        plt.close(fig)
    return res
