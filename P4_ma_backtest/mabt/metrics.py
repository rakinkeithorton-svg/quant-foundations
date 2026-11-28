"""Performance metrics. Pure functions.

Conventions: daily SIMPLE net returns; Sharpe annualised by sqrt(trading_days);
CAGR from the equity curve over calendar time (365.25-day years).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TRADING_DAYS


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                 trading_days: int = TRADING_DAYS) -> float:
    """Annualised Sharpe from daily returns. NaN if the series has no variance
    (e.g. a strategy that never traded)."""
    excess = returns - risk_free_rate / trading_days
    sd = excess.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(trading_days))


def sharpe_standard_error(sharpe: float, n_obs: int,
                          trading_days: int = TRADING_DAYS) -> float:
    """Approximate standard error of an annualised Sharpe estimate (Lo, 2002),
    assuming roughly independent daily returns:

        SE = sqrt( (1 + 0.5 * SR^2) / years )

    It answers: how much could this Sharpe move just from sampling luck?
    """
    if not np.isfinite(sharpe) or n_obs <= 0:
        return float("nan")
    years = n_obs / trading_days
    return float(np.sqrt((1.0 + 0.5 * sharpe**2) / years))


def annualised_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(trading_days))


def cagr_from_equity(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        raise ValueError("Need at least two distinct dates")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def drawdown(equity: pd.Series) -> pd.Series:
    """Fractional distance below the running peak (0 at highs, -0.25 = 25% down)."""
    return equity / equity.cummax() - 1.0


def performance_summary(frame: pd.DataFrame, risk_free_rate: float = 0.0,
                        trading_days: int = TRADING_DAYS) -> dict[str, float]:
    """Headline statistics for one backtest frame (output of run_backtest)."""
    net = frame["net_ret"]
    equity = frame["equity"]
    years = len(net) / trading_days

    sharpe = sharpe_ratio(net, risk_free_rate, trading_days)
    growth = cagr_from_equity(equity)
    max_dd = float(drawdown(equity).min())

    return {
        "cagr": growth,
        "ann_vol": annualised_volatility(net, trading_days),
        "sharpe": sharpe,
        "sharpe_se": sharpe_standard_error(sharpe, len(net), trading_days),
        "max_drawdown": max_dd,
        "calmar": growth / abs(max_dd) if max_dd < 0 else float("nan"),
        "trades": float((frame["turnover"] > 0).sum()),
        "exposure": float(frame["position"].abs().mean()),
        "turnover_per_year": float(frame["turnover"].sum() / years),
        "cost_drag_per_year": float(frame["cost"].sum() / years),
    }


def compare_table(frames: dict[str, pd.DataFrame], risk_free_rate: float = 0.0,
                  trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    """One column per named backtest, one row per statistic."""
    return pd.DataFrame(
        {name: performance_summary(f, risk_free_rate, trading_days)
         for name, f in frames.items()}
    )
