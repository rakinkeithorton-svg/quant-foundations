"""Tests for signals, the backtest engine and metrics.

The most important tests here are the NO-LOOKAHEAD tests. A backtest that
passes every other test but fails these is worse than useless: it is
confidently wrong.
"""

import numpy as np
import pandas as pd
import pytest

from mabt import metrics
from mabt.backtest import run_backtest
from mabt.signals import crossover_signal, sma


def make_prices(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def random_walk(n=1500, seed=0, sigma=0.01):
    rng = np.random.default_rng(seed)
    return make_prices(100 * np.exp(np.cumsum(rng.normal(0, sigma, n))))


# ------------------------------------------------------------------ signals

def test_sma_needs_a_full_window():
    out = sma(make_prices([1, 2, 3, 4, 5]), 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2:].tolist() == pytest.approx([2.0, 3.0, 4.0])


def test_crossover_signal_known_values():
    # fast=2, slow=3 on a hill; worked out by hand in the comments
    #   fast MA: nan 1.5 2.5 3.5 3.5 2.5 1.5
    #   slow MA: nan nan 2.0 3.0 3.33 3.0 2.0
    #   fast>slow:  -   -   T   T   T   F   F
    p = make_prices([1, 2, 3, 4, 3, 2, 1])
    assert crossover_signal(p, 2, 3).tolist() == [0, 0, 1, 1, 1, 0, 0]


def test_long_short_signal_is_minus_one_after_warmup_only():
    p = make_prices([1, 2, 3, 4, 3, 2, 1])
    sig = crossover_signal(p, 2, 3, long_short=True)
    assert sig.tolist() == [0, 0, 1, 1, 1, -1, -1]      # warm-up stays 0, never -1


def test_signal_rejects_fast_not_below_slow():
    with pytest.raises(ValueError):
        crossover_signal(make_prices([1, 2, 3, 4]), 3, 3)


def test_signal_uses_only_past_prices():
    """signal on a truncated history == the same signal computed on the full history."""
    p = random_walk()
    k = 900
    full = crossover_signal(p, 20, 100)
    truncated = crossover_signal(p.iloc[:k], 20, 100)
    pd.testing.assert_series_equal(full.iloc[:k], truncated)


# ----------------------------------------------------------------- backtest

def test_backtest_hand_calculated_example():
    # prices: 100 -> 110 -> 121 -> 121 -> 108.9 ; signal on at day 1, off at day 3
    p = make_prices([100, 110, 121, 121, 108.9])
    sig = pd.Series([0, 1, 1, 0, 0], index=p.index, dtype=float)
    bt = run_backtest(p, sig, cost_bps=10, lag=1)
    # position (lag 1): 0 0 1 1 0 ; gross: 0 0 .10 0 0
    assert bt["position"].tolist() == [0, 0, 1, 1, 0]
    # turnover: 0 0 1 0 1 -> cost .001 on days 2 and 4
    assert bt["net_ret"].tolist() == pytest.approx([0, 0, 0.099, 0, -0.001])
    assert bt["equity"].iloc[-1] == pytest.approx(1.099 * 0.999)


def test_zero_cost_net_equals_gross():
    p = random_walk()
    bt = run_backtest(p, crossover_signal(p, 10, 50), cost_bps=0)
    pd.testing.assert_series_equal(bt["net_ret"], bt["gross_ret"], check_names=False)


def test_higher_costs_never_raise_final_equity():
    p = random_walk()
    sig = crossover_signal(p, 5, 20)
    finals = [run_backtest(p, sig, c)["equity"].iloc[-1] for c in (0, 5, 25, 100)]
    assert finals == sorted(finals, reverse=True)


def test_buy_and_hold_matches_price_ratio_up_to_entry_cost():
    p = random_walk(300)
    bt = run_backtest(p, pd.Series(1.0, index=p.index), cost_bps=0)
    assert bt["equity"].iloc[-1] == pytest.approx(p.iloc[-1] / p.iloc[0])


def test_backtest_rejects_mismatched_index_and_bad_arguments():
    p = make_prices([1, 2, 3, 4])
    other = pd.Series([1.0] * 4, index=pd.bdate_range("2021-01-01", periods=4))
    with pytest.raises(ValueError):
        run_backtest(p, other)
    with pytest.raises(ValueError):
        run_backtest(p, pd.Series(1.0, index=p.index), lag=-1)
    with pytest.raises(ValueError):
        run_backtest(p, pd.Series(1.0, index=p.index), cost_bps=-1)


# ------------------------------------------- THE LOOKAHEAD TESTS (the point)

def test_honest_position_does_not_depend_on_todays_price():
    """Change ONLY the last day's price. With lag=1 no position may change,
    because positions are decided from yesterday's close at the latest."""
    prices = make_prices([100.0] * 40)
    tampered = prices.copy()
    tampered.iloc[-1] = 150.0                       # a big jump on the final day
    a = run_backtest(prices, crossover_signal(prices, 5, 20), lag=1)["position"]
    b = run_backtest(tampered, crossover_signal(tampered, 5, 20), lag=1)["position"]
    pd.testing.assert_series_equal(a, b)


def test_lag_zero_FAILS_that_same_test():
    """The same experiment exposes lag=0: it 'knew' about the jump the same day."""
    prices = make_prices([100.0] * 40)
    tampered = prices.copy()
    tampered.iloc[-1] = 150.0
    a = run_backtest(prices, crossover_signal(prices, 5, 20), lag=0)["position"]
    b = run_backtest(tampered, crossover_signal(tampered, 5, 20), lag=0)["position"]
    assert a.iloc[-1] == 0 and b.iloc[-1] == 1      # position reacted to today's price


def test_honest_equity_up_to_t_is_unaffected_by_the_future():
    p = random_walk()
    k = 800
    full = run_backtest(p, crossover_signal(p, 20, 100), 10, lag=1)["equity"]
    cut = run_backtest(p.iloc[:k], crossover_signal(p.iloc[:k], 20, 100), 10, lag=1)["equity"]
    pd.testing.assert_series_equal(full.iloc[:k], cut)


def test_lookahead_flatters_a_rule_with_no_edge():
    """On a pure random walk NO timing rule can have an edge, yet the lag=0
    version looks better than the honest one. Averaged over seeds to avoid luck."""
    gaps = []
    for seed in range(12):
        p = random_walk(2000, seed=seed)
        sig = crossover_signal(p, 5, 20)
        honest = metrics.sharpe_ratio(run_backtest(p, sig, 0, lag=1)["net_ret"])
        biased = metrics.sharpe_ratio(run_backtest(p, sig, 0, lag=0)["net_ret"])
        gaps.append(biased - honest)
    assert np.mean(gaps) > 0.3                      # lookahead inflates Sharpe, reliably


# ------------------------------------------------------------------ metrics

def test_sharpe_known_value_and_nan_for_flat_returns():
    assert metrics.sharpe_ratio(pd.Series([0.01, -0.01] * 50)) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(metrics.sharpe_ratio(pd.Series([0.0] * 50)))


def test_sharpe_standard_error_formula_and_shrinks_with_more_data():
    assert metrics.sharpe_standard_error(0.0, 252) == pytest.approx(1.0)        # 1 year, SR 0
    assert metrics.sharpe_standard_error(1.0, 252 * 4) == pytest.approx(np.sqrt(1.5 / 4))
    assert metrics.sharpe_standard_error(0.5, 2520) < metrics.sharpe_standard_error(0.5, 252)
    assert np.isnan(metrics.sharpe_standard_error(float("nan"), 252))


def test_drawdown_known_values():
    dd = metrics.drawdown(make_prices([100, 120, 90, 130, 65]))
    assert dd.tolist() == pytest.approx([0, 0, -0.25, 0, -0.5])


def test_performance_summary_counts_trades_exposure_and_costs():
    p = make_prices([100, 110, 121, 121, 108.9])
    sig = pd.Series([0, 1, 1, 0, 0], index=p.index, dtype=float)
    s = metrics.performance_summary(run_backtest(p, sig, cost_bps=10, lag=1))
    assert s["trades"] == 2
    assert s["exposure"] == pytest.approx(2 / 5)
    years = 5 / 252
    assert s["cost_drag_per_year"] == pytest.approx(0.002 / years)
    assert s["turnover_per_year"] == pytest.approx(2 / years)
    assert s["max_drawdown"] <= 0


def test_compare_table_shape():
    p = random_walk(400)
    frames = {"a": run_backtest(p, crossover_signal(p, 5, 20), 10),
              "b": run_backtest(p, pd.Series(1.0, index=p.index), 10)}
    t = metrics.compare_table(frames)
    assert list(t.columns) == ["a", "b"]
    assert {"sharpe", "sharpe_se", "max_drawdown", "trades"} <= set(t.index)
