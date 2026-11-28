"""Central configuration.

Every "magic number" in the project lives here, once, with a name.
Frozen dataclass = the config cannot be mutated half-way through a run,
which makes runs reproducible and easy to log.
"""

from __future__ import annotations

from dataclasses import dataclass

TRADING_DAYS = 252  # standard equity convention used to annualise


@dataclass(frozen=True)
class Config:
    tickers: tuple[str, ...] = ("SPY",)
    start: str = "2018-01-01"
    end: str | None = None            # None = up to the latest available
    source: str = "yfinance"          # "yfinance" | "csv" | "synthetic"
    csv_path: str | None = None
    trading_days: int = TRADING_DAYS
    vol_windows: tuple[int, ...] = (21, 63)   # ~1 month and ~1 quarter
    risk_free_rate: float = 0.0       # ANNUAL rate, simple; 0 = raw Sharpe
    show: bool = True                 # open the charts in a window
    save: bool = False                # also write PNGs + summary.csv to output_dir
    output_dir: str = "output"        # only used when save=True
    seed: int = 42                    # only used by the synthetic source

    def __post_init__(self) -> None:
        if self.source not in {"yfinance", "csv", "synthetic"}:
            raise ValueError(f"Unknown source: {self.source!r}")
        if self.source == "csv" and not self.csv_path:
            raise ValueError("source='csv' requires csv_path")
        if self.source != "csv" and not self.tickers:
            raise ValueError("At least one ticker is required")
        if not (self.show or self.save):
            raise ValueError("Nothing to do: enable show and/or save")
        if self.trading_days <= 0:
            raise ValueError("trading_days must be positive")
        if not self.vol_windows or any(w < 2 for w in self.vol_windows):
            raise ValueError("vol_windows must be integers >= 2")
