"""Central configuration: every assumption of the backtest, named once.

A backtest result is only meaningful together with the assumptions that
produced it, so they all live in ONE frozen object that gets printed with
the results.
"""

from __future__ import annotations

from dataclasses import dataclass

TRADING_DAYS = 252


@dataclass(frozen=True)
class Config:
    # --- data ---
    ticker: str = "SPY"
    start: str = "2010-01-01"
    end: str | None = None
    source: str = "yfinance"            # "yfinance" | "csv" | "synthetic"
    synthetic_kind: str = "regime"      # "random" (no edge exists) | "regime" (trends exist)
    csv_path: str | None = None
    seed: int = 42                      # synthetic data only

    # --- strategy ---
    fast: int = 50                      # fast moving-average window (days)
    slow: int = 200                     # slow moving-average window (days)
    mode: str = "long_only"             # "long_only" (1 or 0) | "long_short" (+1 or -1)

    # --- execution assumptions ---
    cost_bps: float = 10.0              # cost per unit of turnover, in basis points
    lag: int = 1                        # days between signal and position. MUST be >= 1

    # --- metrics ---
    trading_days: int = TRADING_DAYS
    risk_free_rate: float = 0.0         # ANNUAL, simple

    # --- robustness ---
    train_fraction: float = 0.6         # in-sample share for the out-of-sample test
    sweep_fast: tuple[int, ...] = (2, 5, 10, 20, 50)
    sweep_slow: tuple[int, ...] = (10, 20, 50, 100, 200)

    # --- output ---
    show: bool = True                   # open chart windows
    save: bool = False                  # also write PNGs + CSVs to output_dir
    output_dir: str = "output"

    def __post_init__(self) -> None:
        if self.source not in {"yfinance", "csv", "synthetic"}:
            raise ValueError(f"Unknown source: {self.source!r}")
        if self.synthetic_kind not in {"random", "regime"}:
            raise ValueError(f"Unknown synthetic_kind: {self.synthetic_kind!r}")
        if self.source == "csv" and not self.csv_path:
            raise ValueError("source='csv' requires csv_path")
        if self.mode not in {"long_only", "long_short"}:
            raise ValueError(f"Unknown mode: {self.mode!r}")
        if not (1 <= self.fast < self.slow):
            raise ValueError("Need 1 <= fast < slow")
        if self.lag < 1:
            raise ValueError(
                "lag must be >= 1: a signal computed from today's close cannot "
                "earn today's return (that is lookahead bias)"
            )
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be >= 0")
        if not (0.2 <= self.train_fraction <= 0.9):
            raise ValueError("train_fraction must be between 0.2 and 0.9")
        if not (self.show or self.save):
            raise ValueError("Nothing to do: enable show and/or save")
        if self.trading_days <= 0:
            raise ValueError("trading_days must be positive")
