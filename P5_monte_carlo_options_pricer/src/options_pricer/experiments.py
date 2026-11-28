import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .models import OptionContract
from .black_scholes import black_scholes_price
from .monte_carlo import monte_carlo_price
from .validation import validate
from .asian import asian_arithmetic_mc
from .hedging import simulate_delta_hedge

def european_experiments(output: Path, paths: int, seed: int):
    base = OptionContract(100, 100, 0.05, 0.20, 1.0)
    bs = black_scholes_price(base)

    # Convergence estimates at log-spaced sample sizes.
    sizes = np.unique(np.maximum(2, (np.geomspace(500, paths, 24).astype(int) // 2) * 2))
    estimates, lows, highs, ses = [], [], [], []
    for n in sizes:
        result = monte_carlo_price(base, int(n), seed, antithetic=True)
        estimates.append(result.price); lows.append(result.ci_lower)
        highs.append(result.ci_upper); ses.append(result.standard_error)

    # 40 cases: call/put × five moneyness levels × four maturities.
    rows, zmat = [], np.zeros((10, 4))
    moneyness = [0.8, 0.9, 1.0, 1.1, 1.2]
    maturities = [0.25, 0.5, 1.0, 2.0]
    labels = []
    for oi, opt in enumerate(["call", "put"]):
        for mi, ratio in enumerate(moneyness):
            label = f"{opt} {ratio:.1f}×"
            labels.append(label)
            for ti, maturity in enumerate(maturities):
                c = OptionContract(100, 100*ratio, 0.05, 0.20, maturity, option_type=opt)
                analytic = black_scholes_price(c)
                mc = monte_carlo_price(c, max(20_000, min(paths, 100_000)),
                                       seed+oi*100+mi*10+ti, antithetic=True)
                report = validate(analytic, mc)
                zmat[oi*5+mi, ti] = report.z_score
                rows.append({"option": opt, "strike_over_spot": ratio,
                             "maturity_years": maturity, "black_scholes": analytic,
                             "monte_carlo": mc.price, "standard_error": mc.standard_error,
                             "z_score": report.z_score,
                             "ci_contains_analytic": report.ci_contains_analytical})
    pd.DataFrame(rows).to_csv(output/"european_summary.csv", index=False)

    # Compare plain and antithetic standard errors at the same terminal path count.
    plain_mc = monte_carlo_price(base, paths, seed, antithetic=False)
    anti_mc = monte_carlo_price(base, paths, seed, antithetic=True)
    anti_gain = plain_mc.standard_error / anti_mc.standard_error if anti_mc.standard_error else float("nan")

    # Terminal distribution.
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(paths)
    terminal = base.spot*np.exp((base.rate-0.5*base.volatility**2)*base.maturity
                                +base.volatility*math.sqrt(base.maturity)*z)

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Black–Scholes vs {paths:,} Monte Carlo paths: validation", fontsize=15, weight="bold")
    ax[0,0].plot(sizes, estimates, label="Monte Carlo estimate")
    ax[0,0].fill_between(sizes, lows, highs, alpha=.2, label="95% CI")
    ax[0,0].axhline(bs, color="orangered", linestyle="--", label=f"Black–Scholes {bs:.4f}")
    ax[0,0].set_xscale("log"); ax[0,0].set_title("Monte Carlo converges to closed form")
    ax[0,0].set_xlabel("Simulated paths"); ax[0,0].set_ylabel("Option price"); ax[0,0].legend()

    ax[0,1].plot(sizes, ses, label="Measured standard error")
    ref = ses[-1]*np.sqrt(sizes[-1]/sizes)
    ax[0,1].plot(sizes, ref, ":", label="1/√N reference")
    ax[0,1].set_xscale("log"); ax[0,1].set_yscale("log")
    ax[0,1].set_title("Sampling error ~1/√N; antithetic SE gain %.2fx" % anti_gain)
    ax[0,1].set_xlabel("Simulated paths"); ax[0,1].set_ylabel("Standard error"); ax[0,1].legend()

    im = ax[1,0].imshow(zmat, cmap="coolwarm", vmin=-2, vmax=2, aspect="auto")
    ax[1,0].set_xticks(range(4), ["0.25y", "0.5y", "1y", "2y"])
    ax[1,0].set_yticks(range(10), labels)
    ax[1,0].set_title("Agreement across 40 cases (z-scores)")
    for i in range(10):
        for j in range(4):
            ax[1,0].text(j, i, f"{zmat[i,j]:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax[1,0], fraction=.046)

    ax[1,1].hist(terminal, bins=90, color="seagreen", alpha=.75)
    ax[1,1].axvline(terminal.mean(), linestyle="--", label="Mean")
    ax[1,1].axvline(np.median(terminal), linestyle=":", label="Median")
    ax[1,1].set_title("Risk-neutral terminal stock-price distribution")
    ax[1,1].set_xlabel("Stock price at expiry"); ax[1,1].set_ylabel("Paths"); ax[1,1].legend()
    fig.tight_layout()
    fig.savefig(output/"european_validation.png", dpi=170)
    plt.close(fig)

def asian_and_hedging_experiments(output: Path, paths: int, hedge_paths: int, seed: int):
    asian_contract = OptionContract(100, 100, 0.05, 0.20, 1.0, option_type="call")
    asian_rows = []
    for method_paths in [paths]:
        asian = asian_arithmetic_mc(asian_contract, method_paths, 52, seed)
        asian_rows.append({"fixings": 52, "paths": method_paths,
                           "arithmetic_control_variate_price": asian.arithmetic_price,
                           "control_variate_standard_error": asian.standard_error,
                           "arithmetic_plain_price": asian.arithmetic_plain_price,
                           "arithmetic_plain_standard_error": asian.arithmetic_plain_se,
                           "geometric_simulated_price": asian.geometric_sim_price,
                           "geometric_simulated_standard_error": asian.geometric_sim_se,
                           "ci_lower": asian.ci_lower, "ci_upper": asian.ci_upper,
                           "geometric_control_price": asian.geometric_control_price,
                           "estimated_beta": asian.beta})
    pd.DataFrame(asian_rows).to_csv(output/"asian_summary.csv", index=False)

    frequencies = [4, 13, 52, 252]
    hedge_rows, distributions = [], {}
    for n_rebal in frequencies:
        no_cost = simulate_delta_hedge(asian_contract, hedge_paths, n_rebal, seed+1, 0)
        with_cost = simulate_delta_hedge(asian_contract, hedge_paths, n_rebal, seed+1, 10)
        distributions[n_rebal] = (no_cost.pnl, with_cost.pnl)
        hedge_rows.append({"rebalances": n_rebal, "mean_pnl_no_cost": no_cost.mean_pnl,
                           "std_pnl_no_cost": no_cost.pnl_std,
                           "mean_pnl_10bps": with_cost.mean_pnl,
                           "std_pnl_10bps": with_cost.pnl_std})
    pd.DataFrame(hedge_rows).to_csv(output/"hedging_summary.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Beyond the formula: path-dependent pricing and delta hedging", fontsize=15, weight="bold")
    ar = asian_rows[0]
    methods = [
        ("Geometric (sim)", ar["geometric_simulated_price"], ar["geometric_simulated_standard_error"]),
        ("Arithmetic", ar["arithmetic_plain_price"], ar["arithmetic_plain_standard_error"]),
        ("Arithmetic + CV", ar["arithmetic_control_variate_price"], ar["control_variate_standard_error"]),
    ]
    for yi, (name, estimate, se) in enumerate(methods):
        ax[0,0].errorbar([estimate], [yi], xerr=[[1.96*se]], fmt="o", capsize=4, label=name)
    ax[0,0].axvline(ar["geometric_control_price"], linestyle="--", color="steelblue",
                    label="Geometric exact value")
    ax[0,0].set_yticks(range(3), [m[0] for m in methods])
    ax[0,0].set_title("Asian pricing: control variate reduces sampling error")
    ax[0,0].set_xlabel("Option price (95% interval)"); ax[0,0].legend(fontsize=8)

    stds = [hedge_rows[i]["std_pnl_no_cost"] for i in range(len(frequencies))]
    ax[0,1].plot(frequencies, stds, marker="o", label="Delta-hedged P&L std")
    ax[0,1].plot(frequencies, stds[0]*np.sqrt(frequencies[0]/np.array(frequencies)),
                 ":", label="1/√n reference")
    rng_unhedged = np.random.default_rng(seed+1)
    z_unhedged = rng_unhedged.standard_normal(hedge_paths)
    st_unhedged = asian_contract.spot*np.exp((asian_contract.rate-0.5*asian_contract.volatility**2)
                    *asian_contract.maturity+asian_contract.volatility*np.sqrt(asian_contract.maturity)*z_unhedged)
    unhedged_pnl = black_scholes_price(asian_contract)-np.maximum(st_unhedged-asian_contract.strike, 0.0)
    ax[0,1].axhline(np.std(unhedged_pnl, ddof=1), color="orangered", linestyle="--",
                    label="Unhedged short call")
    ax[0,1].set_xscale("log"); ax[0,1].set_yscale("log")
    ax[0,1].set_title("Hedging error risk vs rebalance frequency")
    ax[0,1].set_xlabel("Rebalances over option life"); ax[0,1].set_ylabel("Std of terminal P&L"); ax[0,1].legend()

    means0 = [hedge_rows[i]["mean_pnl_no_cost"] for i in range(4)]
    meansc = [hedge_rows[i]["mean_pnl_10bps"] for i in range(4)]
    ses = [hedge_rows[i]["std_pnl_no_cost"]/np.sqrt(hedge_paths) for i in range(4)]
    x = np.arange(4); w = .36
    ax[1,0].bar(x-w/2, means0, w, label="No transaction costs")
    ax[1,0].bar(x+w/2, meansc, w, label="10 bps per trade")
    ax[1,0].errorbar(x-w/2, means0, yerr=1.96*np.array(ses), fmt="none", color="black", capsize=3)
    ax[1,0].axhline(0, color="black", linewidth=.8)
    ax[1,0].set_xticks(x, frequencies); ax[1,0].set_title("Average P&L: costs create a negative drag")
    ax[1,0].set_xlabel("Rebalances"); ax[1,0].set_ylabel("Mean hedging P&L"); ax[1,0].legend()

    for n, color in [(4, "darkorange"), (252, "steelblue")]:
        ax[1,1].hist(distributions[n][1], bins=80, alpha=.55, density=False,
                     label=f"{n} rebalances (std {np.std(distributions[n][1], ddof=1):.2f})")
    ax[1,1].set_title("P&L distribution: short call, delta hedged, 10 bps costs")
    ax[1,1].set_xlabel("Terminal hedging P&L"); ax[1,1].set_ylabel("Paths"); ax[1,1].legend()
    fig.tight_layout()
    fig.savefig(output/"asian_and_hedging.png", dpi=170)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Run options pricing and hedging research experiments")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--paths", type=int, default=1_000_000)
    parser.add_argument("--hedge-paths", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    european_experiments(out, args.paths, args.seed)
    asian_and_hedging_experiments(out, args.paths, args.hedge_paths, args.seed)
    print(f"Research outputs saved to: {out.resolve()}")

if __name__ == "__main__":
    main()
