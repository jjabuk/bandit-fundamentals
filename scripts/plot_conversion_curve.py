"""The one picture that justifies the whole toy problem: conversion falls
smoothly with price, but revenue does not peak where conversion is
highest. Without this, "the best arm isn't the one that converts most"
is just an assertion in the README.
"""

import matplotlib.pyplot as plt
import numpy as np

from bandits.environment import BEST_ARM, PRICES, TRUE_CONVERSION, TRUE_REVENUE


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(PRICES))
    labels = [f"€{p:.0f}" for p in PRICES]
    bar_colors = ["#1a73e8" if i == BEST_ARM else "#c7d2e0" for i in range(len(PRICES))]

    axes[0].bar(x, TRUE_CONVERSION, color=bar_colors)
    axes[0].set_title("Conversion rate")
    axes[0].set_ylabel("P(convert)")

    axes[1].bar(x, TRUE_REVENUE, color=bar_colors)
    axes[1].set_title("Expected revenue (price × conversion)")
    axes[1].set_ylabel("revenue")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("price")

    fig.suptitle("Highest conversion (€10) is not the best arm — €12 is")
    fig.tight_layout()
    fig.savefig("figures/conversion_curve.png", dpi=160)
    print("wrote figures/conversion_curve.png")


if __name__ == "__main__":
    main()
