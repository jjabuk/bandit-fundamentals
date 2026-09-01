"""How much to trust the single UCB1 run in the evolution grid: 200
replications per exploration constant c, mean regret plus a 10th-90th
percentile band, same runner.py the epsilon-greedy analysis and
test_scaffold.py both already use.
"""

import csv
import os

import numpy as np

from bandits.environment import PRICES
from bandits.policies import UCB1
from bandits.runner import run

T = 120
N_REPS = 200
SEED = 0

SCHEDULES = {
    "c = 0.1": lambda rng: UCB1(5, reward_scale=PRICES.max(), c=0.1),
    "c = 1.0": lambda rng: UCB1(5, reward_scale=PRICES.max(), c=1.0),
    "c = 4.0": lambda rng: UCB1(5, reward_scale=PRICES.max(), c=4.0),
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
            rows.append({"t": t + 1, "c_label": label, "mean": mean[t], "p10": p10[t], "p90": p90[t]})

    with open("data/ucb1_bands.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "c_label", "mean", "p10", "p90"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/ucb1_bands.csv ({len(rows)} rows, {N_REPS} reps each)")


if __name__ == "__main__":
    main()
