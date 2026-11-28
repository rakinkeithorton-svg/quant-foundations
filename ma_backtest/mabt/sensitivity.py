"""Robustness checks: how much of the result is the idea, and how much is luck?

1. sharpe_grid     -> Sharpe for every (fast, slow) pair. A real edge shows up as a
                      broad region of decent values; a lucky one as one hot cell.
2. in_out_of_sample -> pick the best pair using ONLY the first part of the data,
                      then judge it on the rest. This is the honest version of
                      "I optimised the parameters".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import TRADING_DAYS
from .metrics import sharpe_ratio
from .signals import crossover_signal


def _net_returns(prices: pd.Series, fast: int, slow: int, cost_bps: float,
                 lag: int, long_short: bool) -> pd.Series:
    signal = crossover_signal(prices, fast, slow, long_short)
    return run_backtest(prices, signal, cost_bps, lag)["net_ret"]


def sharpe_grid(
    prices: pd.Series, fasts, slows, cost_bps: float, lag: int, long_short: bool,
    risk_free_rate: float = 0.0, trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Net Sharpe for each (fast, slow); NaN where fast >= slow."""
    grid = pd.DataFrame(np.nan, index=sorted(fasts), columns=sorted(slows), dtype=float)
    grid.index.name, grid.columns.name = "fast", "slow"
    for f in grid.index:
        for s in grid.columns:
            if f < s:
                r = _net_returns(prices, f, s, cost_bps, lag, long_short)
                grid.loc[f, s] = sharpe_ratio(r, risk_free_rate, trading_days)
    return grid


def in_out_of_sample(
    prices: pd.Series, fasts, slows, train_fraction: float, cost_bps: float,
    lag: int, long_short: bool, risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> dict:
    """Select the best (fast, slow) on the first `train_fraction` of the sample,
    then report how that choice performs on the remainder.

    No leakage: every signal uses only past prices, so computing the whole
    series once and slicing returns by date is equivalent to re-running on the
    slices (and the warm-up of the slow average is handled correctly).
    """
    split_idx = int(len(prices) * train_fraction)
    split_date = prices.index[split_idx]
    is_mask = prices.index < split_date

    rows = []
    for f in sorted(fasts):
        for s in sorted(slows):
            if f >= s:
                continue
            r = _net_returns(prices, f, s, cost_bps, lag, long_short)
            rows.append({
                "fast": f, "slow": s,
                "is_sharpe": sharpe_ratio(r[is_mask], risk_free_rate, trading_days),
                "oos_sharpe": sharpe_ratio(r[~is_mask], risk_free_rate, trading_days),
            })
    table = pd.DataFrame(rows)
    usable = table.dropna(subset=["is_sharpe"])
    if usable.empty:
        raise ValueError("No parameter pair produced a defined in-sample Sharpe")

    best = usable.loc[usable["is_sharpe"].idxmax()]
    rank = table["oos_sharpe"].rank(ascending=False, method="min")[best.name]
    oos_rank = int(rank) if np.isfinite(rank) else None   # None = OOS Sharpe undefined

    buy_hold = run_backtest(prices, pd.Series(1.0, index=prices.index), cost_bps, 1)["net_ret"]
    return {
        "split_date": split_date,
        "best_fast": int(best["fast"]),
        "best_slow": int(best["slow"]),
        "is_sharpe": float(best["is_sharpe"]),
        "oos_sharpe": float(best["oos_sharpe"]),
        "oos_rank": oos_rank,
        "n_candidates": len(table),
        "buy_hold_is_sharpe": sharpe_ratio(buy_hold[is_mask], risk_free_rate, trading_days),
        "buy_hold_oos_sharpe": sharpe_ratio(buy_hold[~is_mask], risk_free_rate, trading_days),
    }
