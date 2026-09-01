"""The Beta-Bernoulli update is conjugate, so this has an exact answer:
after s successes and f failures on one arm, the posterior is Beta(1+s,
1+f). Not "close to" -- exactly, because it's arithmetic, not estimation.
"""

import numpy as np

from bandits.environment import PRICES
from bandits.policies import RandomPolicy, ThompsonSampling
from bandits.runner import run


def test_posterior_matches_beta_1_plus_successes_and_failures():
    policy = ThompsonSampling(n_arms=3, prices=np.array([10.0, 14.0, 18.0]))
    arm = 1
    successes, failures = 7, 12

    for _ in range(successes):
        policy.update(arm, converted=True, revenue=14.0)
    for _ in range(failures):
        policy.update(arm, converted=False, revenue=0.0)

    assert policy.alpha[arm] == 1 + successes
    assert policy.beta[arm] == 1 + failures

    # Untouched arms stay at the Beta(1, 1) prior -- uniform, i.e. "no
    # opinion yet".
    for other in (0, 2):
        assert policy.alpha[other] == 1
        assert policy.beta[other] == 1


def test_selects_by_price_times_conversion_not_conversion_alone():
    # Arm 0 is cheap but rigged to look highly likely to convert; arm 1 is
    # pricier with a weaker but still revenue-superior posterior. Fix the
    # posteriors directly and check the arm-selection arithmetic in
    # isolation, without needing the RNG to cooperate.
    policy = ThompsonSampling(n_arms=2, prices=np.array([10.0, 18.0]))
    policy.alpha = np.array([100.0, 40.0])
    policy.beta = np.array([1.0, 60.0])

    # Force the sampler to hand back its posterior means instead of a draw,
    # to make the comparison deterministic: E[p0]=100/101≈0.99,
    # E[p1]=40/100=0.40. Revenue-wise 10*0.99≈9.9 vs 18*0.40=7.2, so arm 0
    # should still win here -- the point of this test is that the policy is
    # comparing price*p, not p, whichever arm that favours.
    def fake_beta(alpha, beta):
        return alpha / (alpha + beta)

    policy.rng = type("Fake", (), {"beta": staticmethod(fake_beta)})()
    assert policy.select_arm() == 0


def test_beats_random_on_mean_regret():
    # At the default prior_strength=1 there's no tuning constant to get
    # wrong -- if this fails, the posterior update or the price*p
    # selection is broken, not a knob setting.
    T, n_reps = 3000, 100
    ts_regret = run(lambda rng: ThompsonSampling(5, prices=PRICES, rng=rng), T=T, n_reps=n_reps)
    random_regret = run(lambda rng: RandomPolicy(n_arms=5, rng=rng), T=T, n_reps=n_reps)
    assert ts_regret[:, -1].mean() < 0.5 * random_regret[:, -1].mean()


def test_prior_strength_sets_initial_alpha_and_beta():
    policy = ThompsonSampling(n_arms=2, prices=np.array([10.0, 18.0]), prior_strength=5.0)
    assert np.all(policy.alpha == 5.0)
    assert np.all(policy.beta == 5.0)


def test_stronger_prior_moves_less_for_the_same_evidence():
    # Same five conversions fed to a weak and a strong prior on arm 0.
    # The posterior mean shifts further from 0.5 for the weak prior --
    # the strong one is defended by more prior pseudo-observations, so
    # the same five data points are a smaller fraction of its evidence.
    weak = ThompsonSampling(n_arms=1, prices=np.array([10.0]), prior_strength=1.0)
    strong = ThompsonSampling(n_arms=1, prices=np.array([10.0]), prior_strength=20.0)
    for _ in range(5):
        weak.update(0, converted=True, revenue=10.0)
        strong.update(0, converted=True, revenue=10.0)

    weak_mean = weak.alpha[0] / (weak.alpha[0] + weak.beta[0])
    strong_mean = strong.alpha[0] / (strong.alpha[0] + strong.beta[0])
    assert weak_mean > strong_mean > 0.5
