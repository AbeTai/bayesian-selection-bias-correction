"""Evaluation metrics."""

import numpy as np


def bernoulli_kl(p_true: float, p_hat: float, eps: float = 1e-6) -> float:
    """KL(Bernoulli(p_true) || Bernoulli(p_hat)), clipped away from 0 and 1."""
    p, q = np.clip([p_true, p_hat], eps, 1 - eps)
    return float(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))
