from ..environment import BEST_ARM


class OraclePolicy:
    """The ceiling. Knows the true optimum and always plays it. Regret is
    identically zero -- if this policy ever shows nonzero regret, the
    scaffolding (not the oracle) is broken.
    """

    def __init__(self, n_arms: int | None = None, rng=None):
        pass

    def select_arm(self) -> int:
        return BEST_ARM

    def update(self, arm: int, converted: bool, revenue: float) -> None:
        pass
