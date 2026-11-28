# mabt: moving-average crossover backtest with honest metrics

Turns a trading idea (fast average crosses slow average) into a signal, charges
transaction costs, and measures Sharpe ratio and drawdown the honest way. It
also runs the SAME rule with lookahead bias, so you can see exactly how much
that single mistake flatters a backtest.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # expect 36 passed
```

Python 3.10 or newer.

## Run

```bash
python -m mabt                                         # SPY 50/200, real data (needs internet)
python -m mabt --ticker QQQ --fast 20 --slow 100 --cost-bps 5
python -m mabt --long-short                            # short when fast < slow
python -m mabt --lag 2                                 # trade the day after the signal
python -m mabt --source synthetic --synthetic-kind random    # a world with NO edge
python -m mabt --source synthetic --synthetic-kind regime    # a world WITH trends
python -m mabt --source synthetic --monte-carlo 40     # distribution over 40 random histories
python -m mabt --save                                  # also write PNGs and CSVs to output/
```

It prints a report, then opens two chart windows (dashboard and robustness
heatmaps). Close the windows to end the program.

## Architecture

```
config.py       one frozen Config: every assumption named once (lag >= 1 enforced)
data.py         load (yfinance | csv | synthetic) then validate_prices()
signals.py      sma(), crossover_signal()           prices -> desired position
backtest.py     run_backtest()                      signal + prices + costs -> returns
metrics.py      Sharpe, Sharpe std. error, drawdown, CAGR, trades, turnover, exposure
sensitivity.py  sharpe_grid(), in_out_of_sample()   how much is luck?
montecarlo.py   many random histories on synthetic data
plots.py        two figures; draws only
pipeline.py     wires everything, runs the four backtests
__main__.py     command line
tests/          hand-calculated cases + NO-LOOKAHEAD tests
```

## The backtest in six lines (backtest.py)

```
ret[t]      = close[t] / close[t-1] - 1
position[t] = signal[t - lag]                 <- lag >= 1 is what makes it honest
turnover[t] = |position[t] - position[t-1]|
cost[t]     = turnover[t] * cost_bps / 10,000
net[t]      = position[t] * ret[t] - cost[t]
equity      = cumprod(1 + net)
```

## Conventions

- Signal at close of day t uses prices up to and including t. It is held from t+lag.
- lag=1 assumes you can trade at the same close that produced the signal
  (market-on-close). lag=2 is a more conservative next-day assumption.
- Costs are bps per unit of turnover (a full entry or exit = 1 unit; a long-short flip = 2).
- Sharpe: mean / std of daily net returns x sqrt(252), risk-free rate annual (default 0).
- Sharpe standard error: sqrt((1 + 0.5 SR^2) / years) (Lo, 2002), assuming roughly
  independent daily returns.
- Buy and hold pays the same entry cost, so the comparison is fair.

## What the four columns mean

| Column | What it is |
|---|---|
| Buy & hold | benchmark, always invested |
| Strategy (net) | the honest result: lagged signal, costs charged |
| Strategy (gross) | same without costs; the gap is the cost drag |
| LOOKAHEAD (INVALID) | today's signal earns today's return; not achievable |

## Known limits

- Single asset, long-only or long-short at 100% size; no position sizing, no leverage costs.
- No slippage model beyond the flat bps figure; no taxes; no short-borrow fees.
- Yahoo data is fine for learning, not institutional quality.
- Moving averages are a teaching example. Most simple rules show no robust edge
  after costs; finding that out honestly is the point.
