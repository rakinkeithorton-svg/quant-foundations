from dataclasses import dataclass
import math
import numpy as np
from .models import OptionContract
from .black_scholes import black_scholes_price, black_scholes_delta

@dataclass(frozen=True)
class HedgeResult:
    rebalances: int
    mean_pnl: float
    pnl_std: float
    mean_pnl_se: float
    pnl: np.ndarray

def simulate_delta_hedge(c: OptionContract, paths=20_000, rebalances=52,
                         seed=99, transaction_cost_bps=0.0) -> HedgeResult:
    if c.option_type != "call":
        raise ValueError("This hedging experiment currently models a short European call.")
    if paths < 2 or rebalances < 1 or transaction_cost_bps < 0:
        raise ValueError("invalid paths, rebalances or transaction costs")
    rng = np.random.default_rng(seed)
    dt = c.maturity/rebalances
    s = np.full(paths, c.spot, dtype=float)
    premium = black_scholes_price(c)
    delta = np.full(paths, black_scholes_delta(c), dtype=float)
    cash = np.full(paths, premium, dtype=float)-delta*s
    cost_rate = transaction_cost_bps/10_000.0
    cash -= cost_rate*np.abs(delta*s)  # initial stock hedge turnover

    for step in range(1, rebalances+1):
        z = rng.standard_normal(paths)
        s *= np.exp((c.rate-c.dividend_yield-0.5*c.volatility**2)*dt
                    + c.volatility*math.sqrt(dt)*z)
        cash *= math.exp(c.rate*dt)
        tau = c.maturity-step*dt
        if step < rebalances:
            new_delta = black_scholes_delta(c, s, tau)
        else:
            new_delta = (s > c.strike).astype(float)
        trade = new_delta-delta
        cash -= trade*s
        cash -= cost_rate*np.abs(trade*s)
        delta = new_delta

    payoff = np.maximum(s-c.strike, 0.0)
    pnl = cash+delta*s-payoff
    return HedgeResult(rebalances, float(pnl.mean()), float(pnl.std(ddof=1)),
                       float(pnl.std(ddof=1)/math.sqrt(paths)), pnl)
