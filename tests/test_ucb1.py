"""Three properties UCB1 has to get right, none of them optional: force
every arm once before the bound means anything, normalise revenue so the
[0,1] assumption behind the bound actually holds, and let the exploration
bonus override a higher mean when an arm barely has any pulls -- that
last one is the entire point of the algorithm, not an edge case.
"""

import numpy as np

from bandits.environment import PRICES
from bandits.policies import UCB1, RandomPolicy
from bandits.runner import run


def test_forces_each_arm_once_before_using_the_bound():
    policy = UCB1(n_arms=4, reward_scale=1.0)
    chosen = []
    for _ in range(4):
        arm = policy.select_arm()
        chosen.append(arm)
        policy.update(arm, converted=False, revenue=0.0)
    assert chosen == [0, 1, 2, 3]


def test_update_normalises_revenue_by_reward_scale():
    policy = UCB1(n_arms=2, reward_scale=20.0)
    policy.update(0, converted=True, revenue=10.0)
    assert policy.counts[0] == 1
    assert policy.norm_sums[0] == 0.5


def test_fewer_pulls_can_beat_a_higher_mean_via_the_bonus():
    policy = UCB1(n_arms=2, reward_scale=1.0)
    # Arm 0: mean 0.6 over 20 pulls. Arm 1: mean 0.5 over 2 pulls -- worse
    # on average, but a tenth of the evidence.
    policy.counts = np.array([20, 2])
    policy.norm_sums = np.array([20 * 0.6, 2 * 0.5])
    policy.t = 49  # select_arm() increments to 50 before computing the bound

    # At t=50: arm 0 -> 0.6 + sqrt(2 ln 50 / 20) ≈ 1.226;
    #          arm 1 -> 0.5 + sqrt(2 ln 50 / 2)  ≈ 2.478.
    # Arm 1 wins on the bonus alone -- a plain "pick the highest mean"
    # policy would get this one wrong.
    assert policy.select_arm() == 1


def test_c_controls_whether_the_bonus_can_flip_the_decision():
    # Same state as the test above -- arm 1 has the worse mean (0.5 vs
    # 0.6) but a tenth of the pulls. At c=1 the bonus flips the decision
    # to arm 1; shrink c enough (here, c=0.05) and arm 0's higher mean
    # wins outright, because there isn't enough bonus left to close a
    # 0.1 gap in the mean. This is select_arm() actually exercised, not
    # a restatement of the formula -- c has to change real behaviour,
    # not just an internal number nothing reads.
    def make(c):
        policy = UCB1(n_arms=2, c=c)
        policy.counts = np.array([20, 2])
        policy.norm_sums = np.array([20 * 0.6, 2 * 0.5])
        policy.t = 49
        return policy

    assert make(c=1.0).select_arm() == 1
    assert make(c=0.05).select_arm() == 0


def test_beats_random_on_mean_regret():
    T, n_reps = 3000, 100
    ucb_regret = run(lambda rng: UCB1(n_arms=5, reward_scale=PRICES.max()), T=T, n_reps=n_reps)
    random_regret = run(lambda rng: RandomPolicy(n_arms=5, rng=rng), T=T, n_reps=n_reps)
    assert ucb_regret[:, -1].mean() < 0.5 * random_regret[:, -1].mean()
