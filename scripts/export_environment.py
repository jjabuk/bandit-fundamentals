"""Python computes, R draws. Same seam already used elsewhere: no reticulate,
just a CSV handed from one language to the other. Run before `r/plot_conversion_curve.R`.
"""

import csv
import os

from bandits.environment import BEST_ARM, PRICES, TRUE_CONVERSION, TRUE_REVENUE


def main() -> None:
    os.makedirs("data", exist_ok=True)
    with open("data/environment.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["price", "conversion", "revenue", "is_best"])
        for i, price in enumerate(PRICES):
            writer.writerow([price, TRUE_CONVERSION[i], TRUE_REVENUE[i], int(i == BEST_ARM)])
    print("wrote data/environment.csv")


if __name__ == "__main__":
    main()
