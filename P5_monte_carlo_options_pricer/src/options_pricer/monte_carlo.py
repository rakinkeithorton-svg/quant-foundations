from dataclasses import dataclass
import math
import numpy as np
from .models import OptionContract

@dataclass(frozen=True)
class MCResult:
    price: float
    standard_error: float
    ci_lower: float
    ci_upper: float
    paths: int
    sample_std: float

def _payoff(terminal, strike, option_type):
    return np.maximum(terminal-strike, 0.0) if option_type == "call" else np.maximum(strike-terminal, 0.0)

def monte_carlo_price(c: OptionContract, paths=1_000_000, seed=42,
                      chunk_size=100_000, antithetic=True) -> MCResult:
    if paths < 2 or chunk_size < 1:
        raise ValueError("paths must be >= 2 and chunk_size >= 1")
    if antithetic and paths % 2:
        raise ValueError("paths must be even when antithetic=True (paired estimator)")
    rng = np.random.default_rng(seed)
    drift = (c.rate-c.dividend_yield-0.5*c.volatility**2)*c.maturity
    diffusion = c.volatility*math.sqrt(c.maturity)
    discount = math.exp(-c.rate*c.maturity)

    # For antithetic sampling, each observation is the average payoff of
    # (Z, -Z). The standard error is calculated across independent pair means.
    n_total, mean, m2 = 0, 0.0, 0.0
    remaining = paths
    while remaining:
        n = min(chunk_size, remaining)
        if antithetic:
            n -= n % 2
            if n == 0:
                n = 2
            z0 = rng.standard_normal(n//2)
            z = np.concatenate((z0, -z0))
            st = c.spot*np.exp(drift+diffusion*z)
            raw = discount*_payoff(st, c.strike, c.option_type)
            x = 0.5*(raw[:n//2] + raw[n//2:])
            remaining -= n
        else:
            z = rng.standard_normal(n)
            st = c.spot*np.exp(drift+diffusion*z)
            x = discount*_payoff(st, c.strike, c.option_type)
            remaining -= n

        batch_n = len(x)
        batch_mean = float(x.mean())
        batch_m2 = float(np.sum((x-batch_mean)**2))
        new_n = n_total+batch_n
        delta = batch_mean-mean
        m2 += batch_m2 + delta*delta*n_total*batch_n/new_n
        mean += delta*batch_n/new_n
        n_total = new_n

    sd = math.sqrt(max(m2/(n_total-1), 0.0))
    se = sd/math.sqrt(n_total)
    z95 = 1.959963984540054
    return MCResult(mean, se, mean-z95*se, mean+z95*se, paths, sd)
