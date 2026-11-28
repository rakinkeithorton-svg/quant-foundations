"""Data layer: load prices from a source, then validate them.

Rule of this module: nothing downstream ever sees raw, unchecked data.
Whatever the source, `load_prices` returns the same thing:
a DataFrame of ADJUSTED close prices, one column per ticker,
indexed by a sorted, unique, timezone-naive DatetimeIndex.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)

MIN_OBSERVATIONS = 30        # fewer rows than this is not a meaningful sample
MAX_FFILL_DAYS = 3           # fill at most a long weekend / holiday gap
MAX_MISSING_FRACTION = 0.05  # a column missing more than 5% is rejected


class DataError(ValueError):
    """Raised when price data cannot be loaded or fails validation."""


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def load_prices(cfg: Config) -> pd.DataFrame:
    loaders = {
        "yfinance": _load_yfinance,
        "csv": _load_csv,
        "synthetic": _load_synthetic,
    }
    raw = loaders[cfg.source](cfg)
    prices = validate_prices(raw)
    logger.info(
        "Loaded %d tickers, %d rows (%s to %s) from %s",
        prices.shape[1], len(prices),
        prices.index[0].date(), prices.index[-1].date(), cfg.source,
    )
    return prices


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

def _load_yfinance(cfg: Config) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataError("yfinance is not installed: pip install yfinance") from exc

    raw = yf.download(
        list(cfg.tickers),
        start=cfg.start,
        end=cfg.end,
        auto_adjust=True,   # prices adjusted for splits AND dividends
        progress=False,
    )
    if raw is None or raw.empty:
        raise DataError(
            f"No data returned for {list(cfg.tickers)}. "
            "Check the ticker symbols and your internet connection."
        )
    return extract_close(raw, cfg.tickers)


def extract_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Pull the adjusted close columns out of a yfinance-style frame.

    Handles both layouts yfinance produces:
      * MultiIndex columns: (field, ticker), e.g. ("Close", "SPY")
      * flat columns:       "Open", "Close", ...  (single ticker)
    """
    def pick(fields) -> str:
        for name in ("Adj Close", "Close"):
            if name in fields:
                return name
        raise DataError("Neither 'Adj Close' nor 'Close' found in downloaded data")

    if isinstance(raw.columns, pd.MultiIndex):
        field = pick(raw.columns.get_level_values(0))
        prices = raw[field].copy()
    else:
        field = pick(raw.columns)
        prices = raw[[field]].copy()
        prices.columns = [tickers[0]]

    prices.columns = [str(c) for c in prices.columns]
    return prices


def _load_csv(cfg: Config) -> pd.DataFrame:
    """CSV layout: first column = date, other columns = one per ticker."""
    try:
        raw = pd.read_csv(cfg.csv_path, index_col=0, parse_dates=True)
    except FileNotFoundError as exc:
        raise DataError(f"CSV file not found: {cfg.csv_path}") from exc
    if cfg.tickers:
        missing = [t for t in cfg.tickers if t not in raw.columns]
        if missing:
            raise DataError(f"Tickers not in CSV columns: {missing}")
        raw = raw[list(cfg.tickers)]
    return raw


def _load_synthetic(cfg: Config) -> pd.DataFrame:
    """Geometric Brownian motion with regime shifts. Offline and reproducible.

    Each ticker gets: ~10% annual drift and ~15% volatility, plus a stress
    episode at 40-55% of the sample: a sharp sell-off (volatility ~40%,
    negative drift) followed by a rebound. That gives the rolling-volatility
    and drawdown charts something realistic to show.
    NOT market data: charts built from it are watermarked.
    """
    dates = pd.bdate_range(cfg.start, cfg.end or "2025-12-31")
    n = len(dates)
    if n < MIN_OBSERVATIONS:
        raise DataError("Synthetic date range is too short")

    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / cfg.trading_days

    frames = {}
    for i, ticker in enumerate(cfg.tickers):
        sigma = np.full(n, 0.15 + 0.03 * i)
        mu = np.full(n, 0.10)
        sigma[int(0.40 * n):int(0.50 * n)] = 0.40
        mu[int(0.40 * n):int(0.44 * n)] = -0.45     # sell-off
        mu[int(0.44 * n):int(0.55 * n)] = 0.30      # rebound

        z = rng.standard_normal(n)
        log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        frames[ticker] = 100.0 * np.exp(np.cumsum(log_ret))

    return pd.DataFrame(frames, index=dates)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate_prices(
    prices: pd.DataFrame,
    max_ffill: int = MAX_FFILL_DAYS,
    max_missing_fraction: float = MAX_MISSING_FRACTION,
) -> pd.DataFrame:
    """Return a clean copy of `prices` or raise DataError. Never silent."""
    prices = prices.copy()

    # 1. Index: real dates, sorted, unique, timezone-naive
    if not isinstance(prices.index, pd.DatetimeIndex):
        try:
            prices.index = pd.to_datetime(prices.index)
        except (ValueError, TypeError) as exc:
            raise DataError("Index could not be parsed as dates") from exc
    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    prices = prices.sort_index()
    dupes = prices.index.duplicated(keep="last")
    if dupes.any():
        logger.warning("Dropping %d duplicate dates", int(dupes.sum()))
        prices = prices[~dupes]
    prices.index.name = "Date"

    # 2. Values: numeric, positive, not mostly missing
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise DataError("No usable price columns")
    if (prices <= 0).any().any():
        raise DataError("Non-positive prices found (log returns would be undefined)")

    missing = prices.isna().mean()
    too_sparse = missing[missing > max_missing_fraction]
    if not too_sparse.empty:
        raise DataError(
            "Too many missing values: "
            + ", ".join(f"{c} ({v:.0%})" for c, v in too_sparse.items())
        )

    # 3. Gaps: fill only short gaps, then keep rows where every ticker has a price
    before = len(prices)
    prices = prices.ffill(limit=max_ffill).dropna(how="any")
    dropped = before - len(prices)
    if dropped:
        logger.info("Dropped %d rows with unfillable gaps", dropped)

    if len(prices) < MIN_OBSERVATIONS:
        raise DataError(
            f"Only {len(prices)} usable rows (need at least {MIN_OBSERVATIONS})"
        )
    return prices
