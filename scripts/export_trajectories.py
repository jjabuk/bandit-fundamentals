"""One run each of random, oracle, epsilon-greedy (three constant rates
plus epsilon decaying as 1/t), UCB1 (three exploration constants), and
Thompson sampling (three prior strengths) -- step by step, not regret
alone: the actual sequence of arms pulled, whether each pull converted,
and the running cost of every choice against the true optimum.
"""

import csv
import os

import numpy as np

from bandits.environment import PRICES, PricingBandit
from bandits.policies import UCB1, EpsilonGreedy, OraclePolicy, RandomPolicy, ThompsonSampling
from bandits.regret import cumulative_regret

T = 120


def run_one(policy_factory, seed: int, name: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    env = PricingBandit(rng=rng)
    policy = policy_factory(rng)
    arms = np.empty(T, dtype=int)
    rows = []
    for t in range(T):
        arm = policy.select_arm()
        converted, revenue = env.pull(arm)
        policy.update(arm, converted, revenue)
        arms[t] = arm
        rows.append(
            {
                "t": t + 1,
                "policy": name,
                "price": float(env.prices[arm]),
                "converted": int(converted),
                "revenue": revenue,
            }
        )
    for row, regret in zip(rows, cumulative_regret(arms)):
        row["cum_regret"] = regret
    return rows


def main() -> None:
    os.makedirs("data", exist_ok=True)
    rows = run_one(lambda rng: RandomPolicy(5, rng=rng), seed=0, name="random")
    rows += run_one(lambda rng: OraclePolicy(), seed=1, name="oracle")
    # Same seed across all four -- common random numbers, so any difference
    # between them is the epsilon schedule, not luck.
    for eps in (0.1, 0.5, 0.9):
        rows += run_one(
            lambda rng, eps=eps: EpsilonGreedy(5, epsilon=eps, rng=rng),
            seed=2,
            name=f"epsilon_{eps}",
        )
    rows += run_one(
        lambda rng: EpsilonGreedy(5, epsilon=lambda t: 1.0 / t, rng=rng),
        seed=2,
        name="epsilon_decay",
    )
    # Same seed again -- UCB1's exploration constant c plays the same role
    # epsilon did: c=0.1 explores less than the proven-safe bound, c=1.0 is
    # the textbook Auer et al. bound, c=4.0 explores well past it.
    for c in (0.1, 1.0, 4.0):
        rows += run_one(
            lambda rng, c=c: UCB1(5, reward_scale=PRICES.max(), c=c),
            seed=2,
            name=f"ucb1_{c}",
        )
    # Same seed again -- Thompson sampling's nearest thing to a knob is
    # prior strength: Beta(1,1) is the default, uninformative prior;
    # Beta(10,10) and Beta(50,50) are still centred on "no opinion" but
    # take that many times more evidence to move.
    for ps in (1, 10, 50):
        rows += run_one(
            lambda rng, ps=ps: ThompsonSampling(5, prices=PRICES, prior_strength=ps, rng=rng),
            seed=2,
            name=f"thompson_{ps}",
        )

    fields = ["t", "policy", "price", "converted", "revenue", "cum_regret"]
    with open("data/trajectories.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/trajectories.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
