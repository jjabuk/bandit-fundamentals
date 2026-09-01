"""Not three points, a curve: c swept log-spaced from 0.1 to 10, 200
replications per value, final-trial regret only (this is a sensitivity
sweep, not a trajectory -- the evolution grid and bands chart already
cover the time axis for the three headline settings).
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
C_VALUES = np.logspace(np.log10(0.1), np.log10(10.0), 15)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    rows = []
    for c in C_VALUES:
        regret = run(lambda rng, c=c: UCB1(5, reward_scale=PRICES.max(), c=c), T=T, n_reps=N_REPS, seed=SEED)
        final = regret[:, -1]
        row = {
            "c": c,
            "mean": final.mean(),
            "p10": np.percentile(final, 10),
            "p90": np.percentile(final, 90),
            "min": final.min(),
            "max": final.max(),
        }
        rows.append(row)
        print(f"c={c:5.2f}: mean={row['mean']:6.1f}  p10={row['p10']:6.1f}  p90={row['p90']:6.1f}  "
              f"min={row['min']:6.1f}  max={row['max']:6.1f}")

    with open("data/ucb1_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["c", "mean", "p10", "p90", "min", "max"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote data/ucb1_sweep.csv ({len(rows)} values of c, {N_REPS} reps each)")


if __name__ == "__main__":
    main()
