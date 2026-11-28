"""Backtest engine: signal + prices + costs -> daily returns and equity.

Vectorised, ~15 lines of real logic. Every line is a modelling decision:

  ret[t]       = close[t] / close[t-1] - 1        return earned DURING day t
  position[t]  = signal[t - lag]                  what we hold during day t
  gross[t]     = position[t] * ret[t]
  turnover[t]  = |position[t] - position[t-1]|    how much we traded
  cost[t]      = turnover[t] * cost_bps / 10,000
  net[t]       = gross[t] - cost[t]
  equity[t]    = cumulative product of (1 + net)

THE LAG IS THE WHOLE LESSON.
  lag = 1 (honest):    the signal from the close of day t-1 is held during day t.
  lag = 0 (INVALID):   the signal from the close of day t is credited with day
                       t's return, i.e. you "knew" today's close before it
                       happened. This is lookahead bias. lag=0 exists in this
                       code only so you can SEE how much it flatters a strategy.

Execution assumption at lag=1: you can trade at the same close that produced
the signal (market-on-close). Use lag=2 for a more conservative "trade the
next day" assumption.
"""

from __future__ import annotations

import pandas as pd


def run_backtest(
    prices: pd.Series, signal: pd.Series, cost_bps: float = 0.0, lag: int = 1
) -> pd.DataFrame:
    """Return a DataFrame with ret, signal, position, turnover, gross_ret,
    cost, net_ret, equity (growth of 1, net of costs)."""
    if lag < 0:
        raise ValueError("lag must be >= 0")
    if cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")
    if not prices.index.equals(signal.index):
        raise ValueError("prices and signal must share the same index")

    ret = (prices / prices.shift(1) - 1.0).fillna(0.0)
    position = signal.shift(lag).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (cost_bps / 10_000.0)
    gross = position * ret
    net = gross - cost

    return pd.DataFrame({
        "ret": ret,
        "signal": signal,
        "position": position,
        "turnover": turnover,
        "gross_ret": gross,
        "cost": cost,
        "net_ret": net,
        "equity": (1.0 + net).cumprod(),
    })
