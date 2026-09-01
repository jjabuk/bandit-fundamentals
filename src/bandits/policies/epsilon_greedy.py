from collections.abc import Callable

import numpy as np


class EpsilonGreedy:
    """Explore with probability epsilon, otherwise take the best mean seen
    so far. epsilon can be a constant or a schedule ``epsilon(t) -> float``
    (e.g. ``lambda t: 1 / t`` for the decaying variant).

    Unseen arms carry a mean of -inf, not 0 -- with a real reward floor of 0
    this is the same set as "untried", but it also produces the property
    that makes epsilon=0 legible: ties always resolve to the lowest index,
    so a greedy run with no exploration locks onto arm 0 forever after its
    first (and only) pull, whatever that pull returned.

    A constant epsilon pays a fixed exploration cost on every single pull,
    for the rest of time -- that fixed rate is why its regret is linear in
    T, not sublinear. Decaying it (1/t or slower) is what makes exploration
    a phase that ends rather than a permanent tax.
    """

    def __init__(
        self,
        n_arms: int,
        epsilon: float | Callable[[int], float] = 0.1,
        rng: np.random.Generator | None = None,
    ):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms, dtype=int)
        self.revenue_sums = np.zeros(n_arms)
        self.t = 0
        self.rng = rng or np.random.default_rng()

    def _eps(self) -> float:
        return self.epsilon(self.t) if callable(self.epsilon) else self.epsilon

    def select_arm(self) -> int:
        self.t += 1
        if self.rng.random() < self._eps():
            return int(self.rng.integers(self.n_arms))
        means = np.where(self.counts > 0, self.revenue_sums / np.maximum(self.counts, 1), -np.inf)
        return int(np.argmax(means))

    def update(self, arm: int, converted: bool, revenue: float) -> None:
        self.counts[arm] += 1
        self.revenue_sums[arm] += revenue
