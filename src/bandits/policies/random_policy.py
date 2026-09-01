import numpy as np


class RandomPolicy:
    """The floor. Picks uniformly, learns nothing. Regret grows linearly in
    T by construction -- every pull has the same chance of being the best
    arm as any other, forever.
    """

    def __init__(self, n_arms: int, rng: np.random.Generator | None = None):
        self.n_arms = n_arms
        self.rng = rng or np.random.default_rng()

    def select_arm(self) -> int:
        return int(self.rng.integers(self.n_arms))

    def update(self, arm: int, converted: bool, revenue: float) -> None:
        pass
