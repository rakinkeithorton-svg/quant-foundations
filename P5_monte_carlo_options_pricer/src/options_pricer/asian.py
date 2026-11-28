from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import norm
from .models import OptionContract

@dataclass(frozen=True)
class AsianResult:
    arithmetic_price: float
    standard_error: float
    ci_lower: float
    ci_upper: float
    geometric_control_price: float
    beta: float
    paths: int
    arithmetic_plain_price: float
    arithmetic_plain_se: float
    geometric_sim_price: float
    geometric_sim_se: float

def geometric_asian_price(c: OptionContract, fixings: int) -> float:
    # Discrete geometric average at t_j=j*T/m, j=1,...,m.
    if fixings < 1:
        raise ValueError("fixings must be >= 1")
    if c.maturity == 0:
        payoff = max(c.spot-c.strike, 0.0) if c.option_type == "call" else max(c.strike-c.spot, 0.0)
        return payoff
    if c.volatility == 0:
        times = np.arange(1, fixings+1)*c.maturity/fixings
        avg = c.spot*np.exp((c.rate-c.dividend_yield)*times).prod()**(1/fixings)
        payoff = max(avg-c.strike, 0.0) if c.option_type == "call" else max(c.strike-avg, 0.0)
        return math.exp(-c.rate*c.maturity)*payoff

    times = np.arange(1, fixings+1, dtype=float)*c.maturity/fixings
    mean_log = math.log(c.spot)+(c.rate-c.dividend_yield-0.5*c.volatility**2)*times.mean()
    cov_sum = np.minimum.outer(times, times).sum()
    var_log = c.volatility**2*cov_sum/(fixings**2)
    sd = math.sqrt(var_log)
    d2 = (mean_log-math.log(c.strike))/sd
    d1 = d2+sd
    eg = math.exp(mean_log+0.5*var_log)
    disc = math.exp(-c.rate*c.maturity)
    if c.option_type == "call":
        return disc*(eg*norm.cdf(d1)-c.strike*norm.cdf(d2))
    return disc*(c.strike*norm.cdf(-d2)-eg*norm.cdf(-d1))

def asian_arithmetic_mc(c: OptionContract, paths=100_000, fixings=52,
                        seed=123, chunk_size=10_000) -> AsianResult:
    if paths < 2 or fixings < 1 or chunk_size < 1:
        raise ValueError("paths >= 2, fixings >= 1 and chunk_size >= 1 required")
    rng = np.random.default_rng(seed)
    times = np.arange(1, fixings+1)*c.maturity/fixings
    dt = c.maturity/fixings
    drift = (c.rate-c.dividend_yield-0.5*c.volatility**2)*dt
    vol = c.volatility*math.sqrt(dt)
    disc = math.exp(-c.rate*c.maturity)
    geo_exact = geometric_asian_price(c, fixings)

    # Estimate arithmetic payoff X and geometric payoff Y jointly.
    xs, ys = [], []
    left = paths
    while left:
        n = min(chunk_size, left)
        z = rng.standard_normal((n, fixings))
        log_paths = math.log(c.spot)+np.cumsum(drift+vol*z, axis=1)
        prices = np.exp(log_paths)
        arithmetic_avg = prices.mean(axis=1)
        geometric_avg = np.exp(log_paths.mean(axis=1))
        if c.option_type == "call":
            x = disc*np.maximum(arithmetic_avg-c.strike, 0.0)
            y = disc*np.maximum(geometric_avg-c.strike, 0.0)
        else:
            x = disc*np.maximum(c.strike-arithmetic_avg, 0.0)
            y = disc*np.maximum(c.strike-geometric_avg, 0.0)
        xs.append(x); ys.append(y)
        left -= n

    x = np.concatenate(xs); y = np.concatenate(ys)
    var_y = np.var(y, ddof=1)
    beta = float(np.cov(x, y, ddof=1)[0, 1]/var_y) if var_y > 0 else 0.0
    adjusted = x-beta*(y-geo_exact)
    price = float(adjusted.mean())
    se = float(adjusted.std(ddof=1)/math.sqrt(paths))
    plain_price = float(x.mean())
    plain_se = float(x.std(ddof=1)/math.sqrt(paths))
    geo_sim_price = float(y.mean())
    geo_sim_se = float(y.std(ddof=1)/math.sqrt(paths))
    z95 = 1.959963984540054
    return AsianResult(price, se, price-z95*se, price+z95*se, geo_exact, beta, paths,
                       plain_price, plain_se, geo_sim_price, geo_sim_se)
