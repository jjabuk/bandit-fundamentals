import numpy as np


class UCB1:
    """UCB1's confidence bound assumes rewards live in [0, 1]; ours are
    revenue in [0, price_max]. Statistics are kept on ``revenue /
    reward_scale`` so the bound applies to a quantity that is actually in
    range -- get this wrong and UCB1 looks broken (it explores far too much
    or far too little) without raising anything.

    Untried arms are forced first, in index order, exactly once each --
    ``sqrt(log t / 0)`` is not a number, so the bound cannot even be
    evaluated before every arm has one pull.

    ``c`` scales the exploration bonus: ``c * sqrt(2 ln t / n)``. ``c=1``
    is the textbook bound (Auer et al., 2002) with a proven O(log T)
    regret guarantee. It's a knob, not a hyperparameter to tune away --
    turning it down chases a lower constant in the bound at the cost of
    the guarantee itself; turning it up pays for confidence the proof
    never asked for.
    """

    def __init__(
        self,
        n_arms: int,
        reward_scale: float = 1.0,
        c: float = 1.0,
        rng: np.random.Generator | None = None,
    ):
        self.n_arms = n_arms
        self.reward_scale = reward_scale
        self.c = c
        self.counts = np.zeros(n_arms, dtype=int)
        self.norm_sums = np.zeros(n_arms)
        self.t = 0

    def select_arm(self) -> int:
        self.t += 1
        untried = np.flatnonzero(self.counts == 0)
        if untried.size > 0:
            return int(untried[0])
        means = self.norm_sums / self.counts
        bonus = self.c * np.sqrt(2 * np.log(self.t) / self.counts)
        return int(np.argmax(means + bonus))

    def update(self, arm: int, converted: bool, revenue: float) -> None:
        self.counts[arm] += 1
        self.norm_sums[arm] += revenue / self.reward_scale
