"""Monte Carlo evaluation of the Bayes risk of each estimator."""

from dataclasses import dataclass, field

import numpy as np

from selection_bias.data import Covariate, FloatArray, draw_biased_sample, population_proportion
from selection_bias.estimators import bayes, maximum_likelihood, sample_mean
from selection_bias.metrics import bernoulli_kl

METHODS = ("Sample mean", "MLE", "Bayes (proposed)")


@dataclass(frozen=True)
class Config:
    """Coefficients are drawn from N(beta_mean, beta_cov), which also serves as the prior."""

    covariate: Covariate = field(default_factory=Covariate)
    beta_mean: tuple[float, float] = (0.0, 1.0)
    beta_std: tuple[float, float] = (1.0, 1.0)
    n_trials: int = 200
    seed: int = 0


def bayes_risk(n_samples: int, center: float, config: Config) -> FloatArray:
    """Average KL divergence over coefficients drawn from the prior, ordered as METHODS."""
    rng = np.random.default_rng(config.seed)
    prior_mean = np.array(config.beta_mean)
    prior_cov = np.diag(np.square(config.beta_std))

    losses = np.empty((config.n_trials, len(METHODS)))
    for trial in range(config.n_trials):
        beta = rng.multivariate_normal(prior_mean, prior_cov)
        p_true = population_proportion(beta, config.covariate)
        x, y = draw_biased_sample(beta, config.covariate, n_samples, center, rng)
        estimates = (
            sample_mean(y),
            maximum_likelihood(x, y, config.covariate),
            bayes(x, y, config.covariate, prior_mean, prior_cov, rng),
        )
        losses[trial] = [bernoulli_kl(p_true, p_hat) for p_hat in estimates]
    return losses.mean(axis=0)
