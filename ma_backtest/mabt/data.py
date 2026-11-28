"""Data layer: load ONE asset's adjusted close prices, then validate them.

Whatever the source, `load_prices` returns the same thing: a float Series of
adjusted close prices with a sorted, unique, timezone-naive DatetimeIndex.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)

MIN_OBSERVATIONS = 30
MAX_FFILL_DAYS = 3
MAX_MISSING_FRACTION = 0.05


class DataError(ValueError):
    """Raised when price data cannot be loaded or fails validation."""


def load_prices(cfg: Config) -> pd.Series:
    loaders = {
        "yfinance": _load_yfinance,
        "csv": _load_csv,
        "synthetic": _load_synthetic,
    }
    prices = validate_prices(loaders[cfg.source](cfg)).iloc[:, 0]
    prices.name = cfg.ticker
    logger.info("Loaded %s: %d rows (%s to %s) from %s",
                cfg.ticker, len(prices), prices.index[0].date(),
                prices.index[-1].date(), cfg.source)
    return prices


# ---------------------------------------------------------------- sources

def _load_yfinance(cfg: Config) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataError("yfinance is not installed: pip install yfinance") from exc
    raw = yf.download(cfg.ticker, start=cfg.start, end=cfg.end,
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise DataError(f"No data returned for {cfg.ticker!r}. "
                        "Check the symbol and your internet connection.")
    return extract_close(raw, (cfg.ticker,))


def extract_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Pull the adjusted close column(s) out of a yfinance-style frame
    (handles both MultiIndex (field, ticker) and flat columns)."""
    def pick(fields) -> str:
        for name in ("Adj Close", "Close"):
            if name in fields:
                return name
        raise DataError("Neither 'Adj Close' nor 'Close' found in downloaded data")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[pick(raw.columns.get_level_values(0))].copy()
    else:
        prices = raw[[pick(raw.columns)]].copy()
        prices.columns = [tickers[0]]
    prices.columns = [str(c) for c in prices.columns]
    return prices


def _load_csv(cfg: Config) -> pd.DataFrame:
    """CSV layout: first column = date; then one column per ticker."""
    try:
        raw = pd.read_csv(cfg.csv_path, index_col=0, parse_dates=True)
    except FileNotFoundError as exc:
        raise DataError(f"CSV file not found: {cfg.csv_path}") from exc
    if cfg.ticker in raw.columns:
        return raw[[cfg.ticker]]
    if raw.shape[1] == 1:
        return raw
    raise DataError(f"Column {cfg.ticker!r} not in CSV (columns: {list(raw.columns)})")


def _load_synthetic(cfg: Config) -> pd.DataFrame:
    """Offline, reproducible prices where we KNOW the ground truth.

    kind="random": geometric Brownian motion, constant drift and volatility.
        Past prices carry NO information about future returns, so a timing rule
        has no real edge here. Any apparent edge is luck or a bug.
    kind="regime": two-state Markov chain switching between a bull regime
        (+22% drift, 12% vol) and a bear regime (-25% drift, 26% vol), average
        regime length about 250 days. Trends exist by construction, so a
        trend-following rule CAN have a genuine edge here.
    """
    dates = pd.bdate_range(cfg.start, cfg.end or "2025-12-31")
    n = len(dates)
    if n < MIN_OBSERVATIONS:
        raise DataError("Synthetic date range is too short")

    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / cfg.trading_days

    if cfg.synthetic_kind == "random":
        mu = np.full(n, 0.08)
        sigma = np.full(n, 0.16)
    else:
        stay = 0.996                                  # ~250 trading days per regime
        flips = rng.random(n) > stay
        state = np.cumsum(flips) % 2                  # 0 = bull, 1 = bear
        mu = np.where(state == 0, 0.22, -0.25)
        sigma = np.where(state == 0, 0.12, 0.26)

    z = rng.standard_normal(n)
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    prices = 100.0 * np.exp(np.cumsum(log_ret))
    return pd.DataFrame({cfg.ticker: prices}, index=dates)


# ------------------------------------------------------------- validation

def validate_prices(
    prices: pd.DataFrame,
    max_ffill: int = MAX_FFILL_DAYS,
    max_missing_fraction: float = MAX_MISSING_FRACTION,
) -> pd.DataFrame:
    """Return a clean copy of `prices` or raise DataError. Never silent."""
    prices = prices.copy()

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

    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise DataError("No usable price columns")
    if (prices <= 0).any().any():
        raise DataError("Non-positive prices found")

    missing = prices.isna().mean()
    too_sparse = missing[missing > max_missing_fraction]
    if not too_sparse.empty:
        raise DataError("Too many missing values: "
                        + ", ".join(f"{c} ({v:.0%})" for c, v in too_sparse.items()))

    before = len(prices)
    prices = prices.ffill(limit=max_ffill).dropna(how="any")
    if before - len(prices):
        logger.info("Dropped %d rows with unfillable gaps", before - len(prices))

    if len(prices) < MIN_OBSERVATIONS:
        raise DataError(f"Only {len(prices)} usable rows (need at least {MIN_OBSERVATIONS})")
    return prices
