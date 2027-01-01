"""Estimators of the population proportion P(Y=1)."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from selection_bias.data import (
    Covariate,
    FloatArray,
    add_intercept,
    population_proportion,
)
from selection_bias.gibbs import sample_posterior


def sample_mean(y: FloatArray) -> float:
    """Ignore the selection bias and average the observed labels."""
    return float(y.mean())


def maximum_likelihood(x: FloatArray, y: FloatArray, covariate: Covariate) -> float:
    """Fit a logistic regression and average it over the population distribution of X.

    Falls back to the sample mean when only one class is observed, where the MLE does not exist.
    """
    if np.unique(y).size < 2:
        return sample_mean(y)
    model = LogisticRegression(alpha=0, max_iter=1000).fit(x[:, None], y)
    return population_proportion(np.array([model.intercept_[0], model.coef_[0, 0]]), covariate)


def bayes(
    x: FloatArray,
    y: FloatArray,
    covariate: Covariate,
    prior_mean: FloatArray,
    prior_cov: FloatArray,
    rng: np.random.Generator,
    n_burn: int = 500,
    n_draws: int = 2000,
) -> float:
    """Posterior mean of P(Y=1), the Bayes-optimal estimate under KL loss."""
    draws = sample_posterior(add_intercept(x), y, prior_mean, prior_cov, rng, n_burn, n_draws)
    return float(population_proportion(draws, covariate).mean())
