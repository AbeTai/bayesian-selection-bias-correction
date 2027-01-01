"""Reproduce the figures in the README.

Usage: uv run python scripts/run_experiments.py [--trials 200] [--seed 0]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from selection_bias.experiment import METHODS, Config, bayes_risk

FIGURES = Path(__file__).resolve().parent.parent / "figures"


def report(name: str, xlabel: str, xs: list[float], risks: np.ndarray) -> None:
    print(f"\n| {xlabel} | " + " | ".join(METHODS) + " |")
    print("|---" * (len(METHODS) + 1) + "|")
    for x, row in zip(xs, risks, strict=True):
        print(f"| {x} | " + " | ".join(f"{value:.5f}" for value in row) + " |")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method, values in zip(METHODS, risks.T, strict=True):
        ax.plot(xs, values, marker="o", label=method)
    ax.set(xlabel=xlabel, ylabel="Bayes risk (mean KL divergence)", yscale="log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = Config(n_trials=args.trials, seed=args.seed)
    FIGURES.mkdir(exist_ok=True)

    sizes = [50, 100, 200, 400, 800]
    risks = np.array([bayes_risk(n, center=2.0, config=config) for n in sizes])
    report("risk_by_sample_size", "Sample size", sizes, risks)

    centers = [-4, -2, 0, 2, 4]
    risks = np.array([bayes_risk(100, center=c, config=config) for c in centers])
    report("risk_by_selection_center", "Selection center", centers, risks)


if __name__ == "__main__":
    main()
