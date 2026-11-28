"""Metrics: pure functions, no I/O, no plotting, no global state.

Conventions (state them, always; most quant bugs are convention bugs):
  * Inputs are ADJUSTED close prices.
  * Simple return  r_t = P_t / P_{t-1} - 1      -> used for wealth, drawdown,
                                                   Sharpe, VaR (what you earn).
  * Log return     l_t = ln(P_t / P_{t-1})      -> used for volatility
                                                   (additive over time).
  * Rolling windows are TRAILING and require a full window (no look-ahead,
    no half-filled estimates at the start of the sample).
  * Annualisation: volatility x sqrt(trading_days); returns via CAGR on
    calendar time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TRADING_DAYS

Frame = pd.Series | pd.DataFrame


# --------------------------------------------------------------------------
# Returns
# --------------------------------------------------------------------------

def simple_returns(prices: Frame) -> Frame:
    """Day-over-day percentage change. The first row has no prior price, so it is dropped."""
    return (prices / prices.shift(1) - 1.0).iloc[1:]


def log_returns(prices: Frame) -> Frame:
    """Day-over-day log change; sums over time to ln(P_end / P_start)."""
    return np.log(prices / prices.shift(1)).iloc[1:]


# --------------------------------------------------------------------------
# Volatility
# --------------------------------------------------------------------------

def rolling_volatility(
    log_ret: Frame, window: int, trading_days: int = TRADING_DAYS
) -> Frame:
    """Trailing annualised volatility (sample std, ddof=1) of log returns."""
    if window < 2:
        raise ValueError("window must be >= 2")
    return log_ret.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(
        trading_days
    )


def annualised_volatility(log_ret: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(log_ret.std(ddof=1) * np.sqrt(trading_days))


# --------------------------------------------------------------------------
# Wealth and drawdown
# --------------------------------------------------------------------------

def wealth_index(prices: Frame) -> Frame:
    """Growth of 1 unit invested on the first date."""
    return prices / prices.iloc[0]


def drawdown_series(prices: Frame) -> Frame:
    """Fractional distance below the running peak. 0 at new highs, -0.25 = 25% down."""
    wealth = wealth_index(prices)
    return wealth / wealth.cummax() - 1.0


@dataclass(frozen=True)
class DrawdownEpisode:
    """The single worst peak-to-trough episode."""
    depth: float                       # negative, e.g. -0.34
    peak_date: pd.Timestamp
    trough_date: pd.Timestamp
    recovery_date: pd.Timestamp | None  # None = still under water at the end


def worst_drawdown(prices: pd.Series) -> DrawdownEpisode:
    dd = drawdown_series(prices)
    trough = dd.idxmin()
    depth = float(dd.loc[trough])
    if depth == 0.0:                   # price never fell below a prior high
        first = prices.index[0]
        return DrawdownEpisode(0.0, first, first, None)

    peak = prices.loc[:trough].idxmax()
    after = prices.loc[trough:]
    recovered = after[after >= prices.loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    return DrawdownEpisode(depth, peak, trough, recovery)


def longest_underwater_days(dd: pd.Series) -> int:
    """Longest run of consecutive observations below the running peak."""
    underwater = dd < 0
    run_id = (~underwater).cumsum()    # a new id each time we are at a high
    runs = underwater.groupby(run_id).sum()
    return int(runs.max()) if len(runs) else 0


# --------------------------------------------------------------------------
# Performance and risk ratios
# --------------------------------------------------------------------------

def cagr(prices: pd.Series) -> float:
    """Compound annual growth rate over calendar time (365.25-day years)."""
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    if years <= 0:
        raise ValueError("Need at least two distinct dates")
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1.0 / years) - 1.0)


def sharpe_ratio(
    simple_ret: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe: mean excess daily return / daily std * sqrt(trading_days).

    `risk_free_rate` is an ANNUAL rate and is converted to a daily rate.
    Returns NaN if the return series has zero variance.
    """
    excess = simple_ret - risk_free_rate / trading_days
    sd = excess.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(trading_days))


def historical_var_cvar(
    simple_ret: pd.Series, confidence: float = 0.95
) -> tuple[float, float]:
    """One-day historical VaR and CVaR (expected shortfall), as POSITIVE loss fractions."""
    cutoff = simple_ret.quantile(1.0 - confidence)
    tail = simple_ret[simple_ret <= cutoff]
    return float(-cutoff), float(-tail.mean())


# --------------------------------------------------------------------------
# One-stop summary
# --------------------------------------------------------------------------

def summary_table(
    prices: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """One row per ticker with the standard risk/return statistics."""
    rows = {}
    for ticker in prices.columns:
        p = prices[ticker]
        simple = simple_returns(p)
        logr = log_returns(p)
        dd = drawdown_series(p)
        episode = worst_drawdown(p)
        var95, cvar95 = historical_var_cvar(simple, 0.95)
        growth = cagr(p)

        rows[ticker] = {
            "start": p.index[0].date(),
            "end": p.index[-1].date(),
            "observations": len(p),
            "total_return": p.iloc[-1] / p.iloc[0] - 1.0,
            "cagr": growth,
            "ann_vol": annualised_volatility(logr, trading_days),
            "sharpe": sharpe_ratio(simple, risk_free_rate, trading_days),
            "max_drawdown": episode.depth,
            "calmar": growth / abs(episode.depth) if episode.depth < 0 else np.nan,
            "longest_underwater_days": longest_underwater_days(dd),
            "skew": float(simple.skew()),
            "excess_kurtosis": float(simple.kurt()),
            "var_95_1d": var95,
            "cvar_95_1d": cvar95,
        }
    return pd.DataFrame(rows).T
