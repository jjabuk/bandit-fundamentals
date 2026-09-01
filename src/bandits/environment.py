"""The toy problem, fixed once and never touched again.

One product, five price points as arms. Conversion is Bernoulli and falls
with price. The reward that matters is price times conversion, not
conversion on its own -- so the best arm is not the one that converts most
often. At these parameters the highest-converting price (10) loses to the
one two ticks up (12): conversion is nearly saturated at the low end, so
raising price barely costs conversions there, and only starts costing real
money once price passes the inflection around 16.
"""

from dataclasses import dataclass, field

import numpy as np

PRICES = np.array([10.0, 12.0, 14.0, 16.0, 18.0])

# Logistic conversion curve: L / (1 + exp(k * (price - x0))).
_L, _K, _X0 = 0.97, 0.6, 16.0


def true_conversion_rates(prices: np.ndarray = PRICES) -> np.ndarray:
    return _L / (1.0 + np.exp(_K * (prices - _X0)))

TRUE_CONVERSION = true_conversion_rates()
TRUE_REVENUE = PRICES * TRUE_CONVERSION
BEST_ARM = int(np.argmax(TRUE_REVENUE))
BEST_REVENUE = float(TRUE_REVENUE[BEST_ARM])
N_ARMS = len(PRICES)


@dataclass
class PricingBandit:
    """Pulling an arm returns a Bernoulli conversion outcome and the revenue
    that outcome produced (price if converted, 0 otherwise). The environment
    never reveals the true conversion rate -- that is the entire problem.
    """

    prices: np.ndarray = field(default_factory=lambda: PRICES.copy())
    conversion: np.ndarray = field(default_factory=lambda: TRUE_CONVERSION.copy())
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @property
    def n_arms(self) -> int:
        return len(self.prices)

    def pull(self, arm: int) -> tuple[bool, float]:
        converted = bool(self.rng.random() < self.conversion[arm])
        revenue = float(self.prices[arm]) if converted else 0.0
        return converted, revenue
