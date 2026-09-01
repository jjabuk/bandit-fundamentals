"""How much to trust the single Thompson sampling run in the evolution
grid: 200 replications per prior strength, mean regret plus a 10th-90th
percentile band, same runner.py the epsilon-greedy and UCB1 analyses
both already use.
"""

import csv
import os

import numpy as np

from bandits.environment import PRICES
from bandits.policies import ThompsonSampling
from bandits.runner import run

T = 120
N_REPS = 200
SEED = 0

SCHEDULES = {
    "Beta(1,1)": lambda rng: ThompsonSampling(5, prices=PRICES, prior_strength=1, rng=rng),
    "Beta(10,10)": lambda rng: ThompsonSampling(5, prices=PRICES, prior_strength=10, rng=rng),
    "Beta(50,50)": lambda rng: ThompsonSampling(5, prices=PRICES, prior_strength=50, rng=rng),
}


def main() -> None:
    os.makedirs("data", exist_ok=True)
    rows = []
    for label, factory in SCHEDULES.items():
        regret = run(factory, T=T, n_reps=N_REPS, seed=SEED)
        mean = regret.mean(axis=0)
        p10 = np.percentile(regret, 10, axis=0)
        p90 = np.percentile(regret, 90, axis=0)
        final = regret[:, -1]
        print(
            f"{label}: final regret mean={final.mean():.1f}, "
            f"min={final.min():.1f}, max={final.max():.1f}, "
            f"p10={np.percentile(final, 10):.1f}, p90={np.percentile(final, 90):.1f}"
        )
        for t in range(T):
            rows.append({"t": t + 1, "prior_label": label, "mean": mean[t], "p10": p10[t], "p90": p90[t]})

    with open("data/thompson_bands.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "prior_label", "mean", "p10", "p90"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/thompson_bands.csv ({len(rows)} rows, {N_REPS} reps each)")


if __name__ == "__main__":
    main()
