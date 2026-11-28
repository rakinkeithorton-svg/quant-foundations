from dataclasses import dataclass
from .monte_carlo import MCResult

@dataclass(frozen=True)
class Validation:
    analytical: float
    simulated: float
    absolute_error: float
    relative_error_pct: float
    z_score: float
    ci_contains_analytical: bool

def validate(analytical: float, mc: MCResult) -> Validation:
    err = abs(mc.price-analytical)
    rel = 100*err/abs(analytical) if analytical else float("nan")
    z = (mc.price-analytical)/mc.standard_error if mc.standard_error else float("nan")
    return Validation(analytical, mc.price, err, rel, z, mc.ci_lower <= analytical <= mc.ci_upper)
