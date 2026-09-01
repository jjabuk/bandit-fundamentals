"""Regret, defined the one way that matters: against the optimum, not
against what actually happened.

A policy that gets lucky on a bad arm's Bernoulli draw still paid the full
price of picking the bad arm. Scoring against the realised payout instead of
the true expected optimum would let noise cancel out mistakes, which is
exactly the thing regret is supposed to make visible.
"""

import numpy as np

from .environment import TRUE_REVENUE, BEST_REVENUE


def instantaneous_regret(arm: int) -> float:
    return BEST_REVENUE - float(TRUE_REVENUE[arm])


def cumulative_regret(arms_chosen: np.ndarray) -> np.ndarray:
    per_step = np.array([instantaneous_regret(a) for a in arms_chosen])
    return np.cumsum(per_step)
