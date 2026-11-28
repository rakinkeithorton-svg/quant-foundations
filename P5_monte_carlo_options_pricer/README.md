# Monte Carlo Options Pricer — Research Lab v2

A modular educational quantitative-finance project covering:
- Black–Scholes European call/put valuation.
- Risk-neutral Monte Carlo with antithetic variates and chunked simulation.
- Convergence curves, measured standard errors and 1/sqrt(N) reference.
- 40-case validation grid (2 option types × 5 moneyness levels × 4 maturities).
- Terminal stock-price and payoff distribution.
- Arithmetic Asian option pricing using geometric-Asian control variates.
- Discrete delta hedging, hedge-frequency risk, P&L distributions and transaction costs.
- Automated tests and reproducible experiments.

## Install (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Run all experiments

```bash
options-research --output reports --paths 1000000 --seed 42
```

A quicker development run:

```bash
options-research --output reports --paths 100000 --hedge-paths 5000 --seed 42
```

Outputs are saved to the selected directory:
- `european_validation.png`
- `asian_and_hedging.png`
- `european_summary.csv`
- `asian_summary.csv`
- `hedging_summary.csv`

## Run tests

```bash
pytest -q
```

## Research assumptions and caveats

The European pricer assumes European exercise, constant volatility and rates,
continuous dividend yield, frictionless markets and risk-neutral GBM. It simulates
the exact terminal distribution, so no time discretisation is needed for a vanilla
European payoff.

The arithmetic Asian option uses discrete equally spaced fixing dates, excluding
time zero and including maturity. Its geometric-average counterpart has a
lognormal distribution under GBM and is used as a control variate.

The hedging experiment sells a European call at its Black–Scholes value and
rebalances a long-delta stock hedge on a fixed schedule. Cash earns the risk-free
rate. Transaction costs are charged in basis points on traded stock notional,
including the initial hedge. No market impact, bid/ask spread dynamics, funding
spread, borrow cost or volatility misspecification is included.

Confidence intervals quantify Monte Carlo sampling error conditional on the
assumed model; they do not quantify model risk. A successful Black–Scholes
versus Monte Carlo comparison is an implementation cross-check, not proof that
Black–Scholes describes actual markets.


## Interactive graphical dashboard (Plotly + Dash)

The project includes a live, model-driven browser dashboard. Unlike PNG exports,
the graphs are interactive Plotly figures with zoom, pan, hover values and
legend toggles. Changing the inputs and pressing **Run model** recalculates
the pricing and simulation results and redraws the graphs.

Launch it locally:

```bash
options-dashboard
```

Then open `http://127.0.0.1:8050` in your browser.

Controls include spot, strike, rate, volatility, maturity, Monte Carlo path
count, Asian fixing count, hedge path count and random seed.

The dashboard generates:
1. Monte Carlo convergence with a 95% confidence band and Black–Scholes benchmark.
2. Standard error against the 1/sqrt(N) reference.
3. A 40-case call/put, moneyness and maturity z-score heatmap.
4. Risk-neutral terminal stock-price distribution.
5. Arithmetic Asian plain Monte Carlo vs geometric control variate.
6. Delta-hedging risk and transaction-cost drag.
7. Hedging P&L distributions at low and high rebalance frequencies.

The original Matplotlib report generator remains available as an optional
static research-report export. The dashboard itself does not use PNG charts.


### UI fix: numeric input clipping/overlap

The dashboard now applies a cross-browser 44px control height, consistent line
height and padding, and disables the native Safari/Chromium number steppers
that were crowding/clipping the displayed numeric values. The stylesheet is
packaged at `src/options_pricer/assets/dashboard.css` and loads automatically
with Dash. Restart the dashboard after updating the project.
