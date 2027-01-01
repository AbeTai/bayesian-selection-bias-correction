"""Polya-Gamma Gibbs sampler for Bayesian logistic regression (Polson et al., 2013)."""

import numpy as np
from polyagamma import random_polyagamma

from selection_bias.data import FloatArray


def sample_posterior(
    design: FloatArray,
    y: FloatArray,
    prior_mean: FloatArray,
    prior_cov: FloatArray,
    rng: np.random.Generator,
    n_burn: int = 500,
    n_draws: int = 2000,
) -> FloatArray:
    """Return posterior draws of the coefficients with shape (n_draws, n_features).

    Each iteration alternates between
        w_i  | beta ~ PG(1, x_i^T beta)
        beta | w, y ~ N(m, V),  V = (X^T W X + B0^-1)^-1,  m = V (X^T (y - 1/2) + B0^-1 b0)
    """
    prior_precision = np.linalg.inv(prior_cov)
    linear_term = design.T @ (y - 0.5) + prior_precision @ prior_mean

    beta = np.zeros(design.shape[1])
    draws = np.empty((n_draws, design.shape[1]))
    for i in range(n_burn + n_draws):
        w = random_polyagamma(1, design @ beta, random_state=rng)
        precision = (design.T * w) @ design + prior_precision
        # With precision = L L^T, solving against L^T yields noise with covariance V.
        chol = np.linalg.cholesky(precision)
        mean = np.linalg.solve(precision, linear_term)
        beta = mean + np.linalg.solve(chol.T, rng.standard_normal(beta.size))
        if i >= n_burn:
            draws[i - n_burn] = beta
    return draws
