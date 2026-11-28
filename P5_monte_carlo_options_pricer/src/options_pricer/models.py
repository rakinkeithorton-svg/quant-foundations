from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]

@dataclass(frozen=True)
class OptionContract:
    spot: float
    strike: float
    rate: float
    volatility: float
    maturity: float
    dividend_yield: float = 0.0
    option_type: OptionType = "call"

    def __post_init__(self):
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError("spot and strike must be positive")
        if self.volatility < 0 or self.maturity < 0:
            raise ValueError("volatility and maturity must be non-negative")
        if self.option_type not in ("call", "put"):
            raise ValueError("option_type must be call or put")
