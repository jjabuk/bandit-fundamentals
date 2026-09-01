"""The one test that has to pass before writing a single real policy: if the
scaffolding can't tell the ceiling from the floor, nothing built on top of
it means anything.
"""

import numpy as np

from bandits.policies import OraclePolicy, RandomPolicy
from bandits.runner import run


def test_oracle_regret_is_identically_zero():
    regret = run(lambda rng: OraclePolicy(), T=500, n_reps=20)
    assert np.all(regret == 0.0)


def test_random_regret_grows_linearly():
    T = 4000
    regret = run(lambda rng: RandomPolicy(n_arms=5, rng=rng), T=T, n_reps=100)
    mean_regret = regret.mean(axis=0)

    # Linear regret means regret(T/2) is about half of regret(T) -- not the
    # near-zero fraction a sublinear (learning) policy would show.
    half = mean_regret[T // 2 - 1]
    full = mean_regret[-1]
    ratio = half / full
    assert 0.4 < ratio < 0.6, f"expected ~0.5 for linear growth, got {ratio:.3f}"
