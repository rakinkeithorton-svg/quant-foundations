"""Tests for metrics.py.

Style: each test checks a number you can verify by hand, or a property that
must hold for ANY input (e.g. no look-ahead). Quant code that is not tested
against hand-calculable cases is a bug waiting for real money.
"""

import numpy as np
import pandas as pd
import pytest

from quantdash import metrics


def make_prices(values, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


# ---- returns ---------------------------------------------------------------

def test_simple_returns_known_values():
    r = metrics.simple_returns(make_prices([100, 110, 99]))
    assert r.tolist() == pytest.approx([0.10, -0.10])


def test_log_returns_sum_to_total_log_change():
    p = make_prices([100, 103, 99, 105, 110])
    assert metrics.log_returns(p).sum() == pytest.approx(np.log(110 / 100))


def test_returns_drop_first_row_and_keep_dates_aligned():
    p = make_prices([100, 101, 102])
    r = metrics.simple_returns(p)
    assert len(r) == 2 and r.index[0] == p.index[1]


# ---- volatility ------------------------------------------------------------

def test_constant_price_has_zero_volatility():
    p = make_prices([50.0] * 40)
    vol = metrics.rolling_volatility(metrics.log_returns(p), window=10)
    assert vol.dropna().eq(0).all()


def test_rolling_vol_matches_manual_calculation():
    rng = np.random.default_rng(0)
    p = make_prices(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120))))
    lr = metrics.log_returns(p)
    vol = metrics.rolling_volatility(lr, window=21, trading_days=252)
    manual = lr.iloc[-21:].std(ddof=1) * np.sqrt(252)
    assert vol.iloc[-1] == pytest.approx(manual)


def test_rolling_vol_needs_a_full_window():
    p = make_prices(np.linspace(100, 120, 50))
    vol = metrics.rolling_volatility(metrics.log_returns(p), window=21)
    assert vol.iloc[:20].isna().all() and vol.iloc[20:].notna().all()


def test_rolling_vol_has_no_lookahead():
    """Changing a FUTURE price must not change any PAST volatility value."""
    rng = np.random.default_rng(1)
    values = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
    a = make_prices(values)
    b = a.copy()
    b.iloc[-1] *= 1.5                       # tamper with the last day only
    va = metrics.rolling_volatility(metrics.log_returns(a), 21)
    vb = metrics.rolling_volatility(metrics.log_returns(b), 21)
    pd.testing.assert_series_equal(va.iloc[:-1], vb.iloc[:-1])


def test_rolling_vol_rejects_tiny_window():
    with pytest.raises(ValueError):
        metrics.rolling_volatility(make_prices([1, 2, 3]), window=1)


# ---- drawdown --------------------------------------------------------------

def test_drawdown_known_values():
    dd = metrics.drawdown_series(make_prices([100, 120, 90, 130, 65]))
    assert dd.tolist() == pytest.approx([0.0, 0.0, -0.25, 0.0, -0.5])


def test_drawdown_is_never_positive():
    rng = np.random.default_rng(2)
    p = make_prices(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))))
    assert (metrics.drawdown_series(p) <= 0).all()


def test_worst_drawdown_dates_and_recovery():
    p = make_prices([100, 120, 90, 100, 125, 110])
    ep = metrics.worst_drawdown(p)
    assert ep.depth == pytest.approx(-0.25)
    assert ep.peak_date == p.index[1]
    assert ep.trough_date == p.index[2]
    assert ep.recovery_date == p.index[4]   # first close back at/above 120


def test_worst_drawdown_not_recovered_is_none():
    ep = metrics.worst_drawdown(make_prices([100, 120, 60, 70]))
    assert ep.recovery_date is None


def test_worst_drawdown_on_rising_prices_is_zero():
    ep = metrics.worst_drawdown(make_prices([1, 2, 3, 4]))
    assert ep.depth == 0.0


def test_longest_underwater_run():
    dd = metrics.drawdown_series(make_prices([100, 120, 90, 100, 125, 110]))
    # below peak on days 2,3 (run of 2) and day 5 (run of 1)
    assert metrics.longest_underwater_days(dd) == 2


# ---- performance and risk ratios ------------------------------------------

def test_cagr_for_doubling_over_two_years():
    p = pd.Series([100.0, 200.0], index=pd.to_datetime(["2019-01-01", "2021-01-01"]))
    assert metrics.cagr(p) == pytest.approx(np.sqrt(2) - 1, abs=2e-3)


def test_cagr_needs_two_distinct_dates():
    p = pd.Series([100.0, 100.0], index=pd.to_datetime(["2020-01-01", "2020-01-01"]))
    with pytest.raises(ValueError):
        metrics.cagr(p)


def test_sharpe_of_zero_variance_is_nan():
    r = pd.Series([0.001] * 50)
    assert np.isnan(metrics.sharpe_ratio(r))


def test_sharpe_known_value():
    r = pd.Series([0.01, -0.01] * 50)      # mean 0 -> Sharpe 0
    assert metrics.sharpe_ratio(r) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_falls_when_risk_free_rate_rises():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0005, 0.01, 500))
    assert metrics.sharpe_ratio(r, 0.05) < metrics.sharpe_ratio(r, 0.0)


def test_var_cvar_on_uniform_returns():
    r = pd.Series(np.linspace(-0.05, 0.05, 101))
    var, cvar = metrics.historical_var_cvar(r, 0.95)
    assert var == pytest.approx(0.045)
    assert cvar == pytest.approx(0.0475)
    assert cvar >= var                      # tail average is always at least VaR


def test_summary_table_shape_and_consistency():
    rng = np.random.default_rng(4)
    prices = pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 300))) for t in ("A", "B")},
        index=pd.bdate_range("2020-01-01", periods=300),
    )
    s = metrics.summary_table(prices)
    assert list(s.index) == ["A", "B"]
    assert (s["max_drawdown"] <= 0).all()
    assert (s["ann_vol"] > 0).all()
    # Summary must agree with the underlying functions
    assert s.loc["A", "cagr"] == pytest.approx(metrics.cagr(prices["A"]))
