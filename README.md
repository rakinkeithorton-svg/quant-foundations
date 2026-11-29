# Quant Foundations

Five Python projects that build, step by step, the core skills of quantitative
finance: simulation, risk, data handling, backtesting and derivatives pricing.
Each project builds on the one before it, and every result is checked against an
independent calculation (a hand-worked value, a closed-form formula or a second
implementation).

**Author:** Rakin Ahmed, electrical engineering undergraduate
**Language:** Python 3.11, with NumPy, pandas and matplotlib

---

## Contents

| # | Folder | What it demonstrates | Tests |
|---|--------|----------------------|-------|
| 1 | [`01_dice_game/`](01_dice_game) | Expected value worked out by hand and checked by simulating 100,000 rounds; loops, functions, randomness, seeds | script |
| 2 | [`02_kelly_simulator/`](02_kelly_simulator) | Kelly bet sizing; simulated bankroll paths at 5%, 20% and 60% bets; why over-betting a winning game ruins you | script |
| 3 | [`03_returns_dashboard/`](03_returns_dashboard) | Returns, rolling volatility, drawdown, data validation and a three-chart dashboard | 39 |
| 4 | [`04_ma_backtest/`](04_ma_backtest) | Moving-average strategy, transaction costs, Sharpe ratio, drawdown, lookahead bias, parameter sensitivity | 36 |
| 5 | [`05_options_pricer/`](05_options_pricer) | Black-Scholes checked against 1,000,000 Monte Carlo paths; Greeks, implied volatility, Asian option, delta hedging | 56 |

---

## Directory layout

```
quant-foundations/
├── README.md                  <- this file
├── LICENSE
│
├── 01_dice_game/
│   ├── dice_game.py           simulator, checkpoints, theoretical EV
│   └── README.md
│
├── 02_kelly_simulator/
│   ├── kelly_simulator.py     Kelly fraction, growth rate, path simulation
│   │   └── kelly_paths.png    bankroll paths chart
│   └── README.md
|   |  
|   └── kelly_paths.png    bankroll paths chart
│
├── 03_returns_dashboard/
│   ├── quantdash/             the package
│   │   ├── config.py          all settings in one validated place
│   │   ├── data.py            loading and validating prices
│   │   ├── metrics.py         returns, volatility, drawdown, Sharpe, VaR (pure functions)
│   │   ├── plots.py           builds the dashboard figure
│   │   ├── pipeline.py        runs everything in order
│   │   └── __main__.py        command-line entry point
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
│
├── 04_ma_backtest/
│   ├── mabt/                  the package
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── signals.py         turns prices into a trading signal
│   │   ├── backtest.py        lagged position, costs, equity curve
│   │   ├── metrics.py         Sharpe, drawdown, standard error of Sharpe
│   │   ├── sensitivity.py     parameter grid, in-sample vs out-of-sample
│   │   ├── montecarlo.py      many random histories instead of one
│   │   ├── plots.py
│   │   ├── pipeline.py
│   │   └── __main__.py
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
│
└── 05_options_pricer/
    ├── optlab/                the package
    │   ├── config.py
    │   ├── bs.py              Black-Scholes price, Greeks, implied vol, geometric Asian
    │   ├── montecarlo.py      exact sampling, antithetic variates, standard error
    │   ├── paths.py           path simulator, Asian option, control variate
    │   ├── hedge.py           delta-hedging experiment with costs
    │   ├── data.py            optional price history to spot and volatility
    │   ├── plots.py
    │   ├── pipeline.py
    │   └── __main__.py
    ├── tests/
    ├── requirements.txt
    └── README.md
```

---

## Design principles used throughout

- **One-way dependencies.** Calculation modules (`metrics`, `bs`, `signals` and so on)
  never import the pipeline or the plotting code, so each can be tested on its own.
- **Configuration in one place.** A frozen `Config` object names every assumption and
  rejects invalid values with a clear error.
- **Pure functions.** Calculations take inputs and return outputs with no hidden state.
- **Reproducible.** Every random run takes a seed.
- **Tested against ground truth.** Tests use hand-calculated values, synthetic data with a
  known answer, and regression tests for every bug found along the way.
- **Honest accounting.** The backtest lags signals so it cannot look into the future, charges
  transaction costs, and reports uncertainty (standard errors), not only point estimates.

## How the projects connect

| Idea | Introduced in | Used again in |
|------|---------------|---------------|
| Expected value and the law of large numbers | 1 | 5 (an option price is a discounted expected payoff) |
| Seeds and standard error | 1 | 4 (Monte Carlo over histories), 5 (error bars, 1/sqrt(N)) |
| Volatility drag and median vs mean growth | 2 | 5 (the -sigma^2/2 term, mean above median) |
| Returns, annualised volatility, drawdown | 3 | 4 (metrics), 5 (volatility from price history) |
| Costs, lagged signals, no lookahead | 4 | 5 (delta hedging with transaction costs) |

---

## Getting started

Each project is self-contained. Create a virtual environment and install its requirements:

```bash
cd 05_options_pricer            # or any project folder
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m optlab                # prints a report, then opens chart windows
python -m pytest                # run the tests
```

Commands for each project:

| Project | Run | Notes |
|---------|-----|-------|
| 1 | `python dice_game.py` | |
| 2 | `python kelly_simulator.py` | |
| 3 | `python -m quantdash` | add `--save` to also write PNGs |
| 4 | `python -m mabt` | add `--save` to also write PNGs |
| 5 | `python -m optlab` | `--no-show` saves PNGs without opening windows |

Charts open as live windows by default. Projects 3 to 5 also have a headless mode for servers.
Only the `.venv` folder is left out of the repo; recreate it from `requirements.txt`.

---

## Limitations

- Results use synthetic data with known ground truth. Code that downloads live prices
  from Yahoo Finance was written and unit-tested for parsing, but was not exercised
  against the live service while developing.
- The backtests are educational. They ignore taxes, market impact, borrowing costs and
  survivorship bias, and nothing here is trading advice.
- Black-Scholes assumes constant volatility and interest rates and no jumps. Real markets
  show a volatility smile, so a model price is not a market price, and realised volatility
  is not implied volatility.
- A Monte Carlo z-score beyond +/-2 occurs in about 5% of honest runs and is not proof of a bug.

## What I learned

1. **Dice game:** I learned that a simulation is only trustworthy if I can
   check it against something I worked out by hand, so I computed the expected
   value first and then simulated 100,000 rounds to see if they matched. I saw
   the average settle toward the expected value as the number of rounds grew,
   which taught me the law of large numbers and why a fixed random seed makes a
   result reproducible.

2. **Kelly:** I learned that a game with a positive edge can still ruin you if
   you bet too much of your bankroll. Simulating thousands of paths at 5%, 20%
   and 60% bets showed that the typical (median) outcome matters more than the
   average, and that volatility drags growth down. This is why the Kelly
   fraction is a maximum, not a target.
   ![Project Screenshot](kelly_paths.png)

4. **Dashboard:** I learned how everyday quant data work is structured: load
   data, validate it, compute returns, annualised rolling volatility and
   drawdown, then chart them. I also learned to keep calculations as small
   functions that I can test on their own, and to check data for gaps and bad
   values before trusting any number.

5. **Backtest:** I learned that a strategy has to use only information that was
   available at the time, because testing on the same day's price creates
   lookahead bias and inflates the Sharpe ratio. I also learned to include
   transaction costs, to report uncertainty around the Sharpe ratio, and to
   keep out-of-sample data separate so I do not just pick the parameters that
   happened to fit the past.

6. **Options pricer:** I learned that an option price is a discounted expected
   payoff, so I could price the same option two ways, with the Black-Scholes
   formula and with a million Monte Carlo paths, and check that they agree
   within the simulation's error bar. I saw the error shrink like 1 over the
   square root of the number of paths, and I learned why simulated pairs
   (antithetic variates) must be treated as one sample when computing that
   error. Delta hedging also showed me that hedge risk falls as you rebalance
   more, while transaction costs push the average result down.
## Acknowledgements

*(State clearly any tools or help used, for example AI assistance for code review and
explanations, and what you wrote and understood yourself.)*

## License

MIT. See [`LICENSE`](LICENSE).
