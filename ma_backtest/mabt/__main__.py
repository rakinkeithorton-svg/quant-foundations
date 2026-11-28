"""Command line entry point:  python -m mabt --help"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from .config import Config
from .data import DataError
from .montecarlo import monte_carlo, summarise
from .pipeline import BENCH, BIASED, HONEST, Results, run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mabt", description="Moving-average crossover backtest with honest metrics.")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01", help="YYYY-MM-DD")
    p.add_argument("--end", default=None, help="YYYY-MM-DD (default: latest)")
    p.add_argument("--source", choices=["yfinance", "csv", "synthetic"], default="yfinance")
    p.add_argument("--synthetic-kind", choices=["random", "regime"], default="regime",
                   help="random = no edge exists; regime = trends exist")
    p.add_argument("--csv", dest="csv_path", help="CSV path when --source csv")
    p.add_argument("--fast", type=int, default=50, help="fast window (days)")
    p.add_argument("--slow", type=int, default=200, help="slow window (days)")
    p.add_argument("--long-short", action="store_true", help="short when fast < slow")
    p.add_argument("--cost-bps", type=float, default=10.0,
                   help="cost per unit of turnover, in basis points (default 10)")
    p.add_argument("--lag", type=int, default=1,
                   help="days from signal to position; >= 1 (use 2 to trade next day)")
    p.add_argument("--rf", type=float, default=0.0, help="ANNUAL risk-free rate, decimal")
    p.add_argument("--train-fraction", type=float, default=0.6,
                   help="share of data used to pick parameters in the out-of-sample test")
    p.add_argument("--seed", type=int, default=42, help="synthetic data seed")
    p.add_argument("--monte-carlo", type=int, default=0, metavar="N",
                   help="synthetic only: repeat the backtest on N random histories and "
                        "print the distribution of results (no charts)")
    p.add_argument("--save", action="store_true", help="also save PNGs and CSVs")
    p.add_argument("--no-show", action="store_true", help="do not open chart windows")
    p.add_argument("--out", default="output", help="output directory for --save")
    return p


PCT_ROWS = ["cagr", "ann_vol", "max_drawdown", "exposure", "turnover_per_year",
            "cost_drag_per_year"]
LABELS = {
    "cagr": "CAGR", "ann_vol": "Annual volatility", "sharpe": "Sharpe ratio",
    "sharpe_se": "Sharpe std. error", "max_drawdown": "Max drawdown", "calmar": "Calmar",
    "trades": "Number of trades", "exposure": "Time invested",
    "turnover_per_year": "Turnover / year", "cost_drag_per_year": "Cost drag / year",
}


def format_report(res: Results) -> str:
    cfg, t = res.cfg, res.table
    out = res.table.loc[list(LABELS)].copy().astype(object)
    for row in LABELS:
        for col in out.columns:
            v = float(t.loc[row, col])
            if row == "trades":
                out.loc[row, col] = f"{v:.0f}"
            elif row in PCT_ROWS:
                out.loc[row, col] = f"{v:.1%}" if row != "turnover_per_year" else f"{v:.1f}x"
            else:
                out.loc[row, col] = "n/a" if np.isnan(v) else f"{v:.2f}"
    out.index = [LABELS[i] for i in out.index]

    honest, biased, bench = t[HONEST], t[BIASED], t[BENCH]
    inflation = res.biased_grid - res.grid
    pairs = [(2, 10), (5, 20), (10, 50), (20, 100), (50, 200)]
    by_window = "   ".join(f"{f}/{s}: {inflation.loc[f, s]:+.2f}" for f, s in pairs
                           if f in inflation.index and s in inflation.columns)
    lines = [
        "=" * 78,
        f"{cfg.ticker}  {cfg.fast}/{cfg.slow} crossover ({cfg.mode})   "
        f"{res.prices.index[0].date()} to {res.prices.index[-1].date()}   "
        f"cost {cfg.cost_bps:g} bps   lag {cfg.lag}d",
        "=" * 78,
        out.to_string(),
        "",
        "Net Sharpe vs transaction cost (same signal):",
        "  " + "   ".join(f"{int(b):>2d} bps: {s:+.2f}" for b, s in res.cost_sharpes.items()),
        "",
        "LOOKAHEAD BIAS",
        f"  Sharpe with lookahead {biased['sharpe']:+.2f} vs honest {honest['sharpe']:+.2f}: "
        f"the bug adds {biased['sharpe'] - honest['sharpe']:+.2f} of Sharpe that cannot be traded.",
        "  Sharpe added by lookahead, by window (shorter windows lie more):",
        "    " + by_window,
        "",
        "HOW SURE ARE WE?",
        f"  Net Sharpe {honest['sharpe']:+.2f} +/- {2 * honest['sharpe_se']:.2f} (2 std. errors); "
        f"buy & hold {bench['sharpe']:+.2f} +/- {2 * bench['sharpe_se']:.2f}.",
    ]
    diff = honest["sharpe"] - bench["sharpe"]
    lines.append(
        f"  Strategy minus buy & hold = {diff:+.2f}. "
        + ("That gap is smaller than the noise: no reliable difference."
           if abs(diff) < 2 * honest["sharpe_se"] else
           "That gap is larger than 2 std. errors, but see the out-of-sample test."))

    o = res.oos
    lines += [
        "",
        "OUT-OF-SAMPLE TEST (parameters chosen only on data before "
        f"{o['split_date']:%Y-%m-%d})",
        f"  Best in-sample pair {o['best_fast']}/{o['best_slow']}: in-sample Sharpe "
        f"{o['is_sharpe']:+.2f}  ->  out-of-sample {o['oos_sharpe']:+.2f} "
        + (f"(ranked #{o['oos_rank']} of {o['n_candidates']} out-of-sample)."
           if o["oos_rank"] is not None else "(rank undefined)."),
        f"  Buy & hold: in-sample {o['buy_hold_is_sharpe']:+.2f}, "
        f"out-of-sample {o['buy_hold_oos_sharpe']:+.2f}.",
        "",
    ]
    return "\n".join(lines)


def format_monte_carlo(df, cfg: Config) -> str:
    m = summarise(df)
    world = ("RANDOM WALK: no edge exists" if cfg.synthetic_kind == "random"
             else "REGIME world: trends exist")
    return "\n".join([
        "=" * 78,
        f"MONTE CARLO: {int(m['n'])} random histories, {cfg.fast}/{cfg.slow} crossover, "
        f"{cfg.cost_bps:g} bps costs",
        f"World: {world}",
        "=" * 78,
        f"  Honest net Sharpe:   mean {m['honest_mean']:+.2f}   "
        f"5th-95th percentile [{m['honest_p5']:+.2f}, {m['honest_p95']:+.2f}]",
        f"  Buy & hold Sharpe:   mean {m['buy_hold_mean']:+.2f}",
        f"  Strategy minus B&H:  mean {m['diff_mean']:+.2f}; strategy beat buy & hold in "
        f"{m['share_beating_buy_hold']:.0%} of histories",
        f"  Honest Sharpe > 0 in {m['share_honest_positive']:.0%} of histories",
        f"  Lookahead bug inflates Sharpe by {m['lookahead_inflation_mean']:+.2f} on average",
        "",
        "  A single backtest is ONE of these histories. The spread above is how far",
        "  it can be from the truth purely by luck.",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        cfg = Config(
            ticker=args.ticker, start=args.start, end=args.end, source=args.source,
            synthetic_kind=args.synthetic_kind, csv_path=args.csv_path, seed=args.seed,
            fast=args.fast, slow=args.slow,
            mode="long_short" if args.long_short else "long_only",
            cost_bps=args.cost_bps, lag=args.lag, risk_free_rate=args.rf,
            train_fraction=args.train_fraction,
            show=not args.no_show, save=args.save, output_dir=args.out,
        )
        if args.monte_carlo:
            print("\n" + format_monte_carlo(monte_carlo(cfg, args.monte_carlo), cfg))
            return 0
        run(cfg, on_report=lambda r: print("\n" + format_report(r)))
    except (ValueError, DataError) as exc:        # DataError is a ValueError subclass
        logging.getLogger("mabt").error("%s", exc)
        return 1
    if cfg.save:
        print(f"Files saved to: {cfg.output_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
