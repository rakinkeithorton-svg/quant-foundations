"""Tests for config.py, data.py, plots/pipeline smoke test."""

import numpy as np
import pandas as pd
import pytest

from quantdash.config import Config
from quantdash.data import DataError, extract_close, load_prices, validate_prices
from quantdash.pipeline import run


def frame(n=60, cols=("AAA",), start="2021-01-04"):
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {c: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) for c in cols}, index=idx
    )


# ---- Config ---------------------------------------------------------------

def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        Config(source="nope")
    with pytest.raises(ValueError):
        Config(source="csv")                    # needs csv_path
    with pytest.raises(ValueError):
        Config(vol_windows=(1,))
    with pytest.raises(ValueError):
        Config(tickers=())


# ---- yfinance parsing (no network needed) ---------------------------------

def test_extract_close_multiindex_columns():
    idx = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["SPY", "QQQ"]])
    raw = pd.DataFrame(np.arange(12.0).reshape(3, 4) + 1, index=idx, columns=cols)
    out = extract_close(raw, ("SPY", "QQQ"))
    assert list(out.columns) == ["SPY", "QQQ"]
    assert out.iloc[0, 0] == raw[("Close", "SPY")].iloc[0]


def test_extract_close_prefers_adj_close():
    idx = pd.bdate_range("2024-01-01", periods=2)
    cols = pd.MultiIndex.from_product([["Adj Close", "Close"], ["SPY"]])
    raw = pd.DataFrame([[10.0, 99.0], [11.0, 98.0]], index=idx, columns=cols)
    assert extract_close(raw, ("SPY",))["SPY"].tolist() == [10.0, 11.0]


def test_extract_close_flat_columns_single_ticker():
    idx = pd.bdate_range("2024-01-01", periods=2)
    raw = pd.DataFrame({"Open": [1.0, 2.0], "Close": [3.0, 4.0]}, index=idx)
    assert extract_close(raw, ("SPY",))["SPY"].tolist() == [3.0, 4.0]


# ---- validation -------------------------------------------------------------

def test_validate_sorts_and_drops_duplicate_dates():
    df = frame(60)
    messy = pd.concat([df.iloc[30:], df.iloc[:30], df.iloc[[5]]])
    clean = validate_prices(messy)
    assert clean.index.is_monotonic_increasing and clean.index.is_unique


def test_validate_rejects_non_positive_prices():
    df = frame(60)
    df.iloc[10, 0] = 0.0
    with pytest.raises(DataError):
        validate_prices(df)


def test_validate_rejects_mostly_missing_column():
    df = frame(100)
    df.iloc[:20, 0] = np.nan                    # 20% missing
    with pytest.raises(DataError):
        validate_prices(df)


def test_validate_fills_short_gap_but_not_long_gap():
    df = frame(60)
    df.iloc[10:12, 0] = np.nan                  # 2-day gap: filled
    assert len(validate_prices(df)) == 60
    df2 = frame(100)
    df2.iloc[10:16, 0] = np.nan                 # 6-day gap (6% missing > 5%)
    with pytest.raises(DataError):
        validate_prices(df2)


def test_validate_rejects_too_few_rows():
    with pytest.raises(DataError):
        validate_prices(frame(10))


def test_validate_strips_timezone():
    df = frame(60)
    df.index = df.index.tz_localize("America/New_York")
    assert validate_prices(df).index.tz is None


# ---- synthetic source -----------------------------------------------------

def test_synthetic_is_reproducible_and_seed_sensitive():
    base = dict(source="synthetic", tickers=("AAA", "BBB"), start="2020-01-01")
    a = load_prices(Config(**base, seed=7))
    b = load_prices(Config(**base, seed=7))
    c = load_prices(Config(**base, seed=8))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    assert list(a.columns) == ["AAA", "BBB"] and (a > 0).all().all()


# ---- end-to-end smoke tests ------------------------------------------------

def test_pipeline_saves_files_only_when_asked(tmp_path):
    cfg = Config(source="synthetic", tickers=("AAA", "BBB"), start="2020-01-01",
                 show=False, save=True, output_dir=str(tmp_path))
    summary = run(cfg)
    assert (tmp_path / "dashboard_AAA.png").stat().st_size > 10_000
    assert (tmp_path / "dashboard_BBB.png").exists()
    assert (tmp_path / "summary.csv").exists()
    assert set(summary.index) == {"AAA", "BBB"}


def test_pipeline_writes_nothing_by_default(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)   # no real window in tests
    out = tmp_path / "should_not_exist"
    cfg = Config(source="synthetic", tickers=("AAA",), start="2020-01-01",
                 show=True, save=False, output_dir=str(out))
    run(cfg)
    assert not out.exists()


def test_pipeline_show_calls_plt_show_once(monkeypatch):
    import matplotlib.pyplot as plt
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    cfg = Config(source="synthetic", tickers=("AAA", "BBB"), start="2020-01-01", show=True)
    run(cfg)
    assert calls == [1]                 # one blocking call, all windows open together


def test_on_summary_runs_before_show(monkeypatch):
    import matplotlib.pyplot as plt
    order = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: order.append("show"))
    cfg = Config(source="synthetic", tickers=("AAA",), start="2020-01-01", show=True)
    run(cfg, on_summary=lambda s: order.append("summary"))
    assert order == ["summary", "show"]


def test_make_figure_returns_three_panel_figure():
    from quantdash import metrics
    from quantdash.pipeline import make_figure
    cfg = Config(source="synthetic", tickers=("AAA",), start="2020-01-01", show=False, save=True)
    prices = load_prices(cfg)
    summary = metrics.summary_table(prices)
    fig = make_figure(cfg, prices, summary, "AAA")
    assert len(fig.axes) == 3


def test_config_requires_show_or_save():
    with pytest.raises(ValueError):
        Config(show=False, save=False)


def test_pipeline_csv_source_roundtrip(tmp_path):
    path = tmp_path / "prices.csv"
    frame(200, cols=("X", "Y")).to_csv(path, index_label="Date")
    cfg = Config(source="csv", csv_path=str(path), tickers=(), show=False, save=True,
                 output_dir=str(tmp_path / "out"))
    summary = run(cfg)
    assert set(summary.index) == {"X", "Y"}
