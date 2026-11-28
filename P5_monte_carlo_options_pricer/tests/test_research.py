import math
import pytest
from options_pricer.models import OptionContract
from options_pricer.black_scholes import black_scholes_price, black_scholes_delta
from options_pricer.monte_carlo import monte_carlo_price
from options_pricer.asian import geometric_asian_price, asian_arithmetic_mc
from options_pricer.hedging import simulate_delta_hedge

def test_black_scholes_atm_call():
    c = OptionContract(100, 100, .05, .20, 1)
    assert black_scholes_price(c) == pytest.approx(10.45058357, abs=1e-7)

def test_put_call_parity():
    call = OptionContract(100, 100, .05, .20, 1, option_type="call")
    put = OptionContract(100, 100, .05, .20, 1, option_type="put")
    assert black_scholes_price(call)-black_scholes_price(put) == pytest.approx(100-100*math.exp(-.05))

def test_delta_is_between_zero_and_one_for_call():
    c = OptionContract(100, 100, .05, .20, 1)
    assert 0 < black_scholes_delta(c) < 1

def test_mc_close_to_analytic():
    c = OptionContract(100, 100, .05, .20, 1)
    mc = monte_carlo_price(c, 150_000, 17)
    assert abs(mc.price-black_scholes_price(c)) < 4*mc.standard_error

def test_geometric_asian_is_less_than_arithmetic_for_call_typically():
    c = OptionContract(100, 100, .05, .20, 1)
    geo = geometric_asian_price(c, 52)
    arith = asian_arithmetic_mc(c, 30_000, 52, 9)
    assert arith.arithmetic_price > geo

def test_asian_control_variate_has_finite_output():
    c = OptionContract(100, 100, .05, .20, 1)
    result = asian_arithmetic_mc(c, 10_000, 12, 4)
    assert math.isfinite(result.arithmetic_price)
    assert result.standard_error > 0

def test_delta_hedging_returns_finite_pnl():
    c = OptionContract(100, 100, .05, .20, 1)
    result = simulate_delta_hedge(c, 500, 12, 5, 0)
    assert len(result.pnl) == 500
    assert math.isfinite(result.pnl_std)
