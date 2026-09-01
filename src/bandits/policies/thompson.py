import numpy as np


class ThompsonSampling:
    """Beta-Bernoulli on conversion -- that is the thing with a conjugate
    posterior. But the decision is made on revenue: sample a conversion
    probability per arm from its posterior, then pick the arm that
    maximises price times that sampled probability, not the arm with the
    highest sampled probability on its own. Skip the price multiplication
    here and this quietly turns into a CTR bandit that has never heard of
    pricing.

    No separate exploration knob: sampling from a wide posterior already
    produces exploration, and the posterior narrows on its own as evidence
    comes in. The nearest thing to a knob is how confident the prior
    starts out -- ``prior_strength=1`` is Beta(1,1), flat and uninformative;
    Beta(k,k) for larger k is still centred on "no opinion" (E[p]=0.5) but
    takes k times as much evidence to move, because it counts as k prior
    pseudo-observations of each outcome.
    """

    def __init__(
        self,
        n_arms: int,
        prices: np.ndarray,
        prior_strength: float = 1.0,
        rng: np.random.Generator | None = None,
    ):
        self.n_arms = n_arms
        self.prices = np.asarray(prices, dtype=float)
        self.alpha = np.full(n_arms, prior_strength)
        self.beta = np.full(n_arms, prior_strength)
        self.rng = rng or np.random.default_rng()

    def select_arm(self) -> int:
        sampled_p = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(sampled_p * self.prices))

    def update(self, arm: int, converted: bool, revenue: float) -> None:
        if converted:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1
