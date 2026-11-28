"""Monte Carlo on synthetic worlds: what does a backtest tell you, on average?

On real data you get ONE history, so you can never see how lucky or unlucky it
was. On synthetic data we can draw many histories from the same process and
look at the whole distribution of backtest results, and we know the truth
(kind="random": no edge exists; kind="regime": trends exist).

This is the cleanest way to see why a single Sharpe ratio is a noisy number.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .backtest import run_backtest
from .config import Config
from .data import load_prices
from .metrics import sharpe_ratio
from .signals import crossover_signal


def quick_sharpes(prices: pd.Series, cfg: Config) -> dict[str, float]:
    long_short = cfg.mode == "long_short"
    signal = crossover_signal(prices, cfg.fast, cfg.slow, long_short)
    td, rf = cfg.trading_days, cfg.risk_free_rate
    return {
        "honest": sharpe_ratio(run_backtest(prices, signal, cfg.cost_bps, cfg.lag)["net_ret"], rf, td),
        "buy_hold": sharpe_ratio(
            run_backtest(prices, pd.Series(1.0, index=prices.index), cfg.cost_bps, 1)["net_ret"], rf, td),
        "lookahead": sharpe_ratio(run_backtest(prices, signal, cfg.cost_bps, 0)["net_ret"], rf, td),
    }


def monte_carlo(cfg: Config, n_seeds: int) -> pd.DataFrame:
    """One row per random history: honest / buy-and-hold / lookahead Sharpe."""
    if cfg.source != "synthetic":
        raise ValueError("Monte Carlo needs --source synthetic (real data is a single history)")
    if n_seeds < 2:
        raise ValueError("n_seeds must be at least 2")
    rows = {}
    for k in range(cfg.seed, cfg.seed + n_seeds):
        prices = load_prices(replace(cfg, seed=k))
        rows[k] = quick_sharpes(prices, cfg)
    df = pd.DataFrame(rows).T
    df.index.name = "seed"
    return df


def summarise(df: pd.DataFrame) -> dict[str, float]:
    diff = df["honest"] - df["buy_hold"]
    return {
        "n": float(len(df)),
        "honest_mean": float(df["honest"].mean()),
        "honest_p5": float(df["honest"].quantile(0.05)),
        "honest_p95": float(df["honest"].quantile(0.95)),
        "buy_hold_mean": float(df["buy_hold"].mean()),
        "diff_mean": float(diff.mean()),
        "share_beating_buy_hold": float((diff > 0).mean()),
        "lookahead_inflation_mean": float((df["lookahead"] - df["honest"]).mean()),
        "share_honest_positive": float((df["honest"] > 0).mean()),
    }
