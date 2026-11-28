"""Command line entry point:  python -m quantdash --help"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from .config import Config
from .data import DataError
from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quantdash",
        description="Stock returns, rolling volatility and drawdown dashboard.",
    )
    p.add_argument("--tickers", nargs="+", help="e.g. SPY AAPL MSFT (default: SPY)")
    p.add_argument("--start", default="2018-01-01", help="YYYY-MM-DD")
    p.add_argument("--end", default=None, help="YYYY-MM-DD (default: latest)")
    p.add_argument("--source", choices=["yfinance", "csv", "synthetic"], default="yfinance")
    p.add_argument("--csv", dest="csv_path", help="CSV path when --source csv")
    p.add_argument("--windows", nargs="+", type=int, default=[21, 63],
                   help="rolling-volatility windows in trading days")
    p.add_argument("--rf", type=float, default=0.0,
                   help="ANNUAL risk-free rate as a decimal, e.g. 0.04")
    p.add_argument("--save", action="store_true",
                   help="also save PNGs and summary.csv (off by default)")
    p.add_argument("--no-show", action="store_true",
                   help="do not open chart windows (use with --save, e.g. on a server)")
    p.add_argument("--out", default="output", help="output directory for --save")
    p.add_argument("--seed", type=int, default=42, help="synthetic data seed")
    return p


def _display(summary: pd.DataFrame) -> str:
    pct = ["total_return", "cagr", "ann_vol", "max_drawdown", "var_95_1d", "cvar_95_1d"]
    num = ["sharpe", "calmar", "skew", "excess_kurtosis"]
    out = summary.copy()
    for col in pct:
        out[col] = summary[col].astype(float).map(lambda v: f"{v:.2%}")
    for col in num:
        out[col] = summary[col].astype(float).map(lambda v: f"{v:.2f}")
    return out.T.to_string()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    tickers = tuple(args.tickers) if args.tickers else (() if args.source == "csv" else ("SPY",))
    try:
        cfg = Config(
            tickers=tickers, start=args.start, end=args.end, source=args.source,
            csv_path=args.csv_path, vol_windows=tuple(args.windows),
            risk_free_rate=args.rf, show=not args.no_show, save=args.save,
            output_dir=args.out, seed=args.seed,
        )
        # The summary table prints BEFORE the chart windows open
        # (plt.show() blocks until they are closed)
        run(cfg, on_summary=lambda s: print("\n" + _display(s) + "\n"))
    except (ValueError, DataError) as exc:   # DataError is a ValueError subclass
        logging.getLogger("quantdash").error("%s", exc)
        return 1

    if cfg.save:
        print(f"Files saved to: {cfg.output_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
