import numpy as np
import pytest

from selection_bias import (
    Covariate,
    bayes,
    bernoulli_kl,
    draw_biased_sample,
    maximum_likelihood,
    population_proportion,
    sample_mean,
    sample_posterior,
)
from selection_bias.data import add_intercept, sigmoid

BETA = np.array([-0.5, 1.0])
COVARIATE = Covariate()


def test_population_proportion_matches_monte_carlo():
    x = COVARIATE.sample(1_000_000, np.random.default_rng(0))
    expected = sigmoid(add_intercept(x) @ BETA).mean()
    assert population_proportion(BETA, COVARIATE) == pytest.approx(expected, abs=2e-3)


def test_selection_shifts_the_covariate():
    x, y = draw_biased_sample(BETA, COVARIATE, 5000, center=2.0, rng=np.random.default_rng(0))
    assert x.shape == y.shape == (5000,)
    assert x.mean() > COVARIATE.mean + 1


def test_kl_is_zero_only_at_the_truth():
    assert bernoulli_kl(0.3, 0.3) == pytest.approx(0)
    assert bernoulli_kl(0.3, 0.4) > 0
    assert np.isfinite(bernoulli_kl(0.3, 1.0))


def test_posterior_concentrates_around_true_coefficients():
    rng = np.random.default_rng(0)
    x, y = draw_biased_sample(BETA, COVARIATE, 5000, center=0.0, rng=rng)
    draws = sample_posterior(add_intercept(x), y, np.zeros(2), 10 * np.eye(2), rng)
    assert draws.shape == (2000, 2)
    np.testing.assert_allclose(draws.mean(axis=0), BETA, atol=0.2)


def test_model_based_estimators_remove_the_bias():
    rng = np.random.default_rng(0)
    p_true = population_proportion(BETA, COVARIATE)
    x, y = draw_biased_sample(BETA, COVARIATE, 5000, center=2.0, rng=rng)
    assert abs(sample_mean(y) - p_true) > 0.1
    assert maximum_likelihood(x, y, COVARIATE) == pytest.approx(p_true, abs=0.03)
    p_bayes = bayes(x, y, COVARIATE, np.zeros(2), 10 * np.eye(2), rng, n_draws=5000)
    assert p_bayes == pytest.approx(p_true, abs=0.03)


def test_mle_falls_back_when_one_class_is_observed():
    assert maximum_likelihood(np.array([1.0, 2.0]), np.ones(2), COVARIATE) == 1.0
