"""epsilon=1 and epsilon=0 are the two edges where epsilon-greedy collapses
into something else entirely, and both are cheap to pin down exactly.
"""

import numpy as np

from bandits.policies import EpsilonGreedy, RandomPolicy
from bandits.runner import run


def test_epsilon_zero_locks_onto_the_first_arm_pulled():
    rng = np.random.default_rng(0)
    policy = EpsilonGreedy(n_arms=5, epsilon=0.0, rng=rng)
    arms = []
    for _ in range(50):
        arm = policy.select_arm()
        # Feed back a reward of 0 regardless of arm -- with no exploration,
        # a zero reward must still not be enough to make it look elsewhere.
        policy.update(arm, converted=False, revenue=0.0)
        arms.append(arm)
    assert len(set(arms)) == 1, f"expected one arm forever, got {set(arms)}"


def test_epsilon_one_matches_random_within_noise():
    T, n_reps = 3000, 200
    regret_eps1 = run(lambda rng: EpsilonGreedy(n_arms=5, epsilon=1.0, rng=rng), T=T, n_reps=n_reps)
    regret_random = run(lambda rng: RandomPolicy(n_arms=5, rng=rng), T=T, n_reps=n_reps)

    final_eps1 = regret_eps1[:, -1]
    final_random = regret_random[:, -1]

    # Both are pure uniform-random arm selection under the hood, so their
    # final-regret distributions should have the same mean within a couple
    # of standard errors -- not bit-identical trajectories, since epsilon=1
    # consumes one extra random draw per step (the epsilon coin flip) that
    # RandomPolicy never makes, so the two RNG streams diverge immediately.
    se = np.sqrt(final_eps1.var() / n_reps + final_random.var() / n_reps)
    assert abs(final_eps1.mean() - final_random.mean()) < 4 * se
