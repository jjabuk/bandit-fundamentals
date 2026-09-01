"""Final posterior state (alpha, beta per arm) for the same three seeded
Thompson runs already shown in the evolution grid -- same seed, same T,
so the density curves this produces describe exactly the trajectories
already on screen, not a different run.
"""

import csv
import os

import numpy as np

from bandits.environment import PRICES, PricingBandit
from bandits.policies import ThompsonSampling

T = 120
SEED = 2
PRIOR_STRENGTHS = (1, 10, 50)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    rows = []
    for ps in PRIOR_STRENGTHS:
        rng = np.random.default_rng(SEED)
        env = PricingBandit(rng=rng)
        policy = ThompsonSampling(5, prices=PRICES, prior_strength=ps, rng=rng)
        for _ in range(T):
            arm = policy.select_arm()
            converted, revenue = env.pull(arm)
            policy.update(arm, converted, revenue)
        for i, price in enumerate(PRICES):
            rows.append(
                {
                    "prior_strength": ps,
                    "price": float(price),
                    "alpha": policy.alpha[i],
                    "beta": policy.beta[i],
                }
            )

    with open("data/thompson_posteriors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["prior_strength", "price", "alpha", "beta"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/thompson_posteriors.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
