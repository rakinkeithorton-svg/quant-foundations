# quantdash: stock returns, volatility and drawdown dashboard

Loads adjusted close prices, computes the standard risk/return statistics, prints
a summary table, and OPENS a live three-panel chart window per ticker (nothing is
written to disk unless you ask):

1. Growth of $1 (log scale)
2. Rolling annualised volatility (21-day and 63-day, plus the full-sample level)
3. Drawdown from the running peak, with the worst episode called out

The summary table has CAGR, volatility, Sharpe, max drawdown, Calmar, longest time
under water, skew, kurtosis, and 1-day VaR and CVaR. With `--save` it is also
written to `summary.csv` and each chart to a PNG.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer.

## Run

```bash
python -m quantdash                                  # SPY since 2018: table + live chart window
python -m quantdash --tickers SPY AAPL MSFT --start 2015-01-01   # one window per ticker
python -m quantdash --source csv --csv prices.csv    # your own data
python -m quantdash --source synthetic --tickers DEMO   # offline demo, watermarked
python -m quantdash --rf 0.04 --windows 21 63 126       # 4% risk-free, three windows
python -m quantdash --save                           # ALSO write PNGs + summary.csv to output/
python -m quantdash --save --no-show                 # files only (servers, no display)
```

The chart window is a normal matplotlib window: zoom, pan and save buttons are in
its toolbar. Close all windows to end the program. Several tickers open several
windows at once.

### From a Jupyter notebook or your own script

```python
from quantdash.config import Config
from quantdash.pipeline import run

summary = run(Config(tickers=("SPY", "QQQ"), start="2020-01-01"))   # charts appear inline
summary
```

CSV format: first column is the date, every other column is one ticker's adjusted close.

## Test

```bash
pytest
```

## Architecture

```
config.py    ->  one frozen Config object; every constant named once
data.py      ->  load (yfinance | csv | synthetic) then validate_prices()
metrics.py   ->  pure functions: returns, rolling vol, drawdown, ratios
plots.py     ->  build_dashboard() returns a Figure; computes nothing, saves nothing
pipeline.py  ->  wires data -> metrics -> plots; plt.show() and optional saving
__main__.py  ->  command line interface
tests/       ->  hand-checkable numbers + properties (e.g. no look-ahead)
```

Dependency direction is one-way: `plots` and `metrics` never import `data`;
only `pipeline` knows all three. That keeps every layer testable alone.

## Conventions (deliberate, and printed on every chart)

- Adjusted close prices (splits and dividends).
- Volatility: sample standard deviation (ddof=1) of daily LOG returns, times sqrt(252).
- Rolling windows are trailing and need a full window, so there is no look-ahead.
- Sharpe, drawdown, VaR use SIMPLE returns; CAGR uses calendar years (365.25 days).
- Drawdown = price / running maximum - 1.
- Sharpe takes an ANNUAL risk-free rate (default 0) and converts it to a daily rate.
- VaR/CVaR: historical, 95%, one day, reported as positive loss fractions.

## Data hygiene (data.py)

Sorted unique timezone-naive dates; numeric positive prices only; reject columns
more than 5% missing; forward-fill at most 3 days; drop rows still missing; refuse
samples under 30 rows. Every drop is logged, nothing is silently repaired.

## Known limits

- Yahoo data is convenient but not institutional-grade (revisions, outages).
- One-day historical VaR is a rough guide, not a risk system.
- Single-asset analytics; no portfolio weights, benchmark or beta yet.
