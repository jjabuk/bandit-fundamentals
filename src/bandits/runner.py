"""Replications, not single runs. A single trajectory is one draw from a
noisy process; the shape people actually care about (linear vs sublinear
regret) only shows up once the noise is averaged out over many seeds.
"""

from collections.abc import Callable

import numpy as np

from .environment import PricingBandit
from .regret import cumulative_regret


def run(
    policy_factory: Callable[[np.random.Generator], object],
    T: int,
    n_reps: int,
    seed: int = 0,
) -> np.ndarray:
    """Returns an (n_reps, T) array of cumulative regret. Each replication
    gets its own seeded RNG, shared between the environment and the policy
    so a single seed reproduces one full run end to end.
    """
    results = np.empty((n_reps, T))
    for rep in range(n_reps):
        rng = np.random.default_rng(seed + rep)
        env = PricingBandit(rng=rng)
        policy = policy_factory(rng)
        arms_chosen = np.empty(T, dtype=int)
        for t in range(T):
            arm = policy.select_arm()
            converted, revenue = env.pull(arm)
            policy.update(arm, converted, revenue)
            arms_chosen[t] = arm
        results[rep] = cumulative_regret(arms_chosen)
    return results
