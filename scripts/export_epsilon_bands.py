"""How much to trust the single run in the evolution grid: 200 replications
per schedule, mean regret plus a 10th-90th percentile band, using the same
runner.py that already backs tests/test_scaffold.py. "Half the epsilon=0.1
seeds settle on the wrong arm" and "1/t ranges from 0 to 357" shouldn't
just be sentences in a README -- this is where they come from.
"""

import csv
import os

import numpy as np

from bandits.policies import EpsilonGreedy
from bandits.runner import run

T = 120
N_REPS = 200
SEED = 0

SCHEDULES = {
    "ε = 0.1": lambda rng: EpsilonGreedy(5, epsilon=0.1, rng=rng),
    "ε = 0.5": lambda rng: EpsilonGreedy(5, epsilon=0.5, rng=rng),
    "ε = 0.9": lambda rng: EpsilonGreedy(5, epsilon=0.9, rng=rng),
    "ε = 1/t": lambda rng: EpsilonGreedy(5, epsilon=lambda t: 1.0 / t, rng=rng),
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
            rows.append({"t": t + 1, "eps_label": label, "mean": mean[t], "p10": p10[t], "p90": p90[t]})

    with open("data/epsilon_bands.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "eps_label", "mean", "p10", "p90"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/epsilon_bands.csv ({len(rows)} rows, {N_REPS} reps each)")


if __name__ == "__main__":
    main()
