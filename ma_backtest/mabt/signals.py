"""Signals: turn prices into a desired position. Pure functions.

TIMING CONTRACT (read this twice):
    signal[t] is computed from prices up to and INCLUDING the close of day t.
    It is therefore only knowable AT the close of day t, and can be acted on
    no earlier than that. backtest.py enforces this by shifting the signal
    before it is allowed to earn any return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(prices: pd.Series, window: int) -> pd.Series:
    """Trailing simple moving average. NaN until a full window exists."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return prices.rolling(window=window, min_periods=window).mean()


def crossover_signal(
    prices: pd.Series, fast: int, slow: int, long_short: bool = False
) -> pd.Series:
    """Trend rule: be long while the fast average is above the slow average.

    long_only : +1 when fast > slow, else 0
    long_short: +1 when fast > slow, else -1
    During the warm-up (before the slow average exists) the signal is 0.
    """
    if fast >= slow:
        raise ValueError("fast must be < slow")
    fast_ma, slow_ma = sma(prices, fast), sma(prices, slow)
    off_value = -1.0 if long_short else 0.0
    raw = np.where(fast_ma > slow_ma, 1.0, off_value)
    signal = pd.Series(raw, index=prices.index, name="signal")
    return signal.where(slow_ma.notna(), 0.0)
