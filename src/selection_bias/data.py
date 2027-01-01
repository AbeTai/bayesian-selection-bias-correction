"""Synthetic population and the biased sampling mechanism."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Covariate:
    """Known population distribution of the covariate, X ~ N(mean, std^2)."""

    mean: float = 0.0
    std: float = 3.0

    def sample(self, size: int, rng: np.random.Generator) -> FloatArray:
        return rng.normal(self.mean, self.std, size)


def sigmoid(z: FloatArray) -> FloatArray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def add_intercept(x: FloatArray) -> FloatArray:
    return np.column_stack([np.ones_like(x), x])


def population_proportion(
    beta: FloatArray, covariate: Covariate, n_nodes: int = 200
) -> float | FloatArray:
    """P(Y=1) = E_X[sigmoid(b0 + b1 X)], computed by Gauss-Hermite quadrature.

    Accepts one coefficient vector or an array of them with shape (n_draws, 2).
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    x = covariate.mean + covariate.std * nodes
    return sigmoid(beta @ add_intercept(x).T) @ weights / weights.sum()


def draw_biased_sample(
    beta: FloatArray,
    covariate: Covariate,
    n_samples: int,
    center: float,
    rng: np.random.Generator,
    slope: float = 0.5,
) -> tuple[FloatArray, FloatArray]:
    """Draw (x, y) pairs that are observed with P(Z=1 | x) = sigmoid(slope * (x - center)).

    Selection depends on x only, so P(Y | X) is unchanged while P(X) is distorted.
    """
    accepted = np.empty(0)
    while accepted.size < n_samples:
        x = covariate.sample(10 * n_samples, rng)
        keep = rng.random(x.size) < sigmoid(slope * (x - center))
        accepted = np.concatenate([accepted, x[keep]])
    x = accepted[:n_samples]
    y = rng.binomial(1, sigmoid(add_intercept(x) @ beta)).astype(np.float64)
    return x, y
