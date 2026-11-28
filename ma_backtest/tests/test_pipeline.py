"""Tests for config, data, sensitivity and the end-to-end pipeline."""

import numpy as np
import pandas as pd
import pytest

from mabt.config import Config
from mabt.data import DataError, extract_close, load_prices, validate_prices
from mabt.pipeline import BENCH, BIASED, GROSS, HONEST, compute, run
from mabt.sensitivity import in_out_of_sample, sharpe_grid


def synth(kind="random", **kw):
    return Config(source="synthetic", synthetic_kind=kind, start="2012-01-01",
                  show=False, save=True, **kw)


# ------------------------------------------------------------------- config

def test_config_rejects_bad_values():
    for bad in (dict(source="nope"), dict(source="csv"), dict(fast=50, slow=20),
                dict(fast=0), dict(cost_bps=-1), dict(mode="sideways"),
                dict(train_fraction=0.99), dict(synthetic_kind="x"),
                dict(show=False, save=False)):
        with pytest.raises(ValueError):
            Config(**bad)


def test_config_refuses_lag_zero():
    with pytest.raises(ValueError, match="lookahead"):
        Config(lag=0)


# --------------------------------------------------------------------- data

def test_extract_close_multiindex_and_flat():
    idx = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["SPY"]])
    raw = pd.DataFrame(np.arange(6.0).reshape(3, 2) + 1, index=idx, columns=cols)
    assert extract_close(raw, ("SPY",))["SPY"].tolist() == [1.0, 3.0, 5.0]
    flat = pd.DataFrame({"Open": [1.0, 2.0], "Close": [3.0, 4.0]}, index=idx[:2])
    assert extract_close(flat, ("SPY",))["SPY"].tolist() == [3.0, 4.0]


def test_validate_rejects_bad_data():
    idx = pd.bdate_range("2021-01-04", periods=60)
    good = pd.DataFrame({"X": np.linspace(100, 120, 60)}, index=idx)
    bad = good.copy(); bad.iloc[5, 0] = 0.0
    with pytest.raises(DataError):
        validate_prices(bad)
    with pytest.raises(DataError):
        validate_prices(good.iloc[:10])
    messy = pd.concat([good.iloc[30:], good.iloc[:30], good.iloc[[3]]])
    clean = validate_prices(messy)
    assert clean.index.is_monotonic_increasing and clean.index.is_unique


def test_synthetic_reproducible_and_kinds_differ():
    a = load_prices(synth("random", seed=1))
    b = load_prices(synth("random", seed=1))
    c = load_prices(synth("regime", seed=1))
    pd.testing.assert_series_equal(a, b)
    assert not a.equals(c)
    assert (a > 0).all() and isinstance(a, pd.Series)


def test_csv_source(tmp_path):
    path = tmp_path / "p.csv"
    idx = pd.bdate_range("2020-01-01", periods=400)
    pd.DataFrame({"ABC": np.linspace(50, 80, 400)}, index=idx).to_csv(path, index_label="Date")
    cfg = Config(source="csv", csv_path=str(path), ticker="ABC", show=False, save=True)
    assert len(load_prices(cfg)) == 400


# -------------------------------------------------------------- sensitivity

def test_grid_shape_and_blank_cells():
    p = load_prices(synth("regime"))
    g = sharpe_grid(p, [5, 20], [10, 50], 10, 1, False)
    assert g.shape == (2, 2)
    assert np.isnan(g.loc[20, 10])                   # fast >= slow is blank
    assert g.loc[5, 10] == g.loc[5, 10]              # defined


def test_in_out_of_sample_selection_ignores_the_future():
    """Rewrite all prices AFTER the split: the in-sample winner must not change."""
    p = load_prices(synth("regime"))
    args = dict(fasts=[5, 20], slows=[50, 100], train_fraction=0.6, cost_bps=10,
                lag=1, long_short=False)
    a = in_out_of_sample(p, **args)
    tampered = p.copy()
    tampered.loc[tampered.index >= a["split_date"]] *= np.linspace(1, 3, int((p.index >= a["split_date"]).sum()))
    b = in_out_of_sample(tampered, **args)
    assert (a["best_fast"], a["best_slow"]) == (b["best_fast"], b["best_slow"])
    assert a["is_sharpe"] == pytest.approx(b["is_sharpe"])


# ----------------------------------------------------------------- pipeline

def test_compute_runs_four_backtests_with_expected_relationships():
    res = compute(synth("regime"))
    assert set(res.frames) == {BENCH, HONEST, GROSS, BIASED}
    t = res.table
    assert t.loc["cagr", GROSS] >= t.loc["cagr", HONEST]            # costs never help
    assert t.loc["cost_drag_per_year", GROSS] == 0.0
    assert t.loc["sharpe", BIASED] > t.loc["sharpe", HONEST]        # lookahead flatters
    assert list(res.cost_sharpes.index) == [0, 5, 10, 25, 50]
    assert res.cost_sharpes.is_monotonic_decreasing                 # costs only hurt


def test_pipeline_saves_only_when_asked(tmp_path):
    cfg = synth("random", output_dir=str(tmp_path))
    res = run(cfg)
    assert (tmp_path / "dashboard_SPY.png").stat().st_size > 10_000
    assert (tmp_path / "sensitivity_SPY.png").exists()
    assert (tmp_path / "comparison.csv").exists()
    assert len(res.figures) == 2


def test_pipeline_show_calls_plt_show_once_after_report(monkeypatch):
    import matplotlib.pyplot as plt
    order = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: order.append("show"))
    cfg = Config(source="synthetic", start="2012-01-01", show=True, save=False)
    run(cfg, on_report=lambda r: order.append("report"))
    assert order == ["report", "show"]


def test_too_little_data_is_rejected():
    cfg = Config(source="synthetic", start="2024-01-01", end="2024-12-31", show=False, save=True)
    with pytest.raises(ValueError):
        compute(cfg)


# ------------------------------------------------- lookahead by window + Monte Carlo

def test_lookahead_inflation_grows_as_windows_shrink():
    """On random walks (no edge possible) the bug lies far more for short windows."""
    from mabt.montecarlo import quick_sharpes
    short, long_ = [], []
    for seed in range(8):
        p = load_prices(synth("random", seed=seed))
        for f, s, bucket in ((2, 10, short), (50, 200, long_)):
            q = quick_sharpes(p, Config(source="synthetic", fast=f, slow=s, show=False, save=True))
            bucket.append(q["lookahead"] - q["honest"])
    assert np.mean(short) > np.mean(long_) + 0.5
    assert np.mean(short) > 1.0


def test_compute_returns_matching_honest_and_biased_grids(tmp_path):
    res = compute(synth("random", output_dir=str(tmp_path)))
    assert res.grid.shape == res.biased_grid.shape
    assert ((res.biased_grid - res.grid).stack().mean()) > 0       # lookahead flatters on average


def test_pipeline_writes_inflation_csv(tmp_path):
    run(synth("random", output_dir=str(tmp_path)))
    assert (tmp_path / "lookahead_inflation_grid.csv").exists()


def test_monte_carlo_shape_reproducibility_and_guards():
    from mabt.montecarlo import monte_carlo, summarise
    cfg = synth("regime")
    a = monte_carlo(cfg, 5)
    b = monte_carlo(cfg, 5)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["honest", "buy_hold", "lookahead"] and len(a) == 5
    m = summarise(a)
    assert 0.0 <= m["share_beating_buy_hold"] <= 1.0
    with pytest.raises(ValueError):
        monte_carlo(Config(source="csv", csv_path="x.csv", show=False, save=True), 5)
    with pytest.raises(ValueError):
        monte_carlo(cfg, 1)


# --------------------------------------------- regression: heatmap hover crash

def test_heatmap_hover_never_crashes_on_any_cell():
    """Regression: hovering the cell holding the max |Sharpe| raised OverflowError
    (colour-scale limit sat exactly on a data value). Sweep every cell of both panels."""
    from mabt.pipeline import make_figures
    res = compute(synth("random"))
    fig = make_figures(res)[1]
    for ax in fig.axes:
        image = ax.images[0]
        norm = image.norm
        values = np.ma.getdata(image.get_array())[~np.ma.getmaskarray(image.get_array())]
        if norm.vmin < 0:                                   # diverging panel: limits padded
            assert norm.vmax > np.abs(values).max()
        for v in values:
            image.format_cursor_data(np.float64(v))         # must not raise
