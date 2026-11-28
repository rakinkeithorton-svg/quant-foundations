import math
from scipy.stats import norm
from .models import OptionContract

def black_scholes_price(c: OptionContract) -> float:
    s, k, r, q, v, t = c.spot, c.strike, c.rate, c.dividend_yield, c.volatility, c.maturity
    if t == 0:
        return max(s-k, 0.0) if c.option_type == "call" else max(k-s, 0.0)
    if v == 0:
        st = s * math.exp((r-q)*t)
        payoff = max(st-k, 0.0) if c.option_type == "call" else max(k-st, 0.0)
        return math.exp(-r*t)*payoff
    root = v*math.sqrt(t)
    d1 = (math.log(s/k)+(r-q+0.5*v*v)*t)/root
    d2 = d1-root
    if c.option_type == "call":
        return s*math.exp(-q*t)*norm.cdf(d1)-k*math.exp(-r*t)*norm.cdf(d2)
    return k*math.exp(-r*t)*norm.cdf(-d2)-s*math.exp(-q*t)*norm.cdf(-d1)

def black_scholes_delta(c: OptionContract, spot=None, maturity=None):
    # Vectorised delta: accepts either a scalar or a NumPy array of spot prices.
    import numpy as np
    from scipy.special import ndtr
    s = np.asarray(c.spot if spot is None else spot, dtype=float)
    t = c.maturity if maturity is None else float(maturity)
    if t <= 0:
        if c.option_type == "call":
            out = np.where(s > c.strike, 1.0, np.where(s < c.strike, 0.0, 0.5))
        else:
            out = np.where(s < c.strike, -1.0, np.where(s > c.strike, 0.0, -0.5))
    elif c.volatility == 0:
        forward = s*np.exp((c.rate-c.dividend_yield)*t)
        if c.option_type == "call":
            out = np.where(forward > c.strike, np.exp(-c.dividend_yield*t), 0.0)
        else:
            out = np.where(forward < c.strike, -np.exp(-c.dividend_yield*t), 0.0)
    else:
        d1 = (np.log(s/c.strike)+(c.rate-c.dividend_yield+0.5*c.volatility**2)*t)/(c.volatility*np.sqrt(t))
        out = np.exp(-c.dividend_yield*t)*ndtr(d1) if c.option_type == "call" else -np.exp(-c.dividend_yield*t)*ndtr(-d1)
    return float(out) if np.ndim(out) == 0 else out
