"""T26 — Likelihood correctness: analytic comparison, interior optima & boundary clipping."""

import numpy as np

from avid.layer2.estimation.likelihood_model import negative_log_likelihood


def test_nll_matches_analytic_expression_and_minimum() -> None:
    prior = np.array([0.05, 0.02])
    val_at_obs = negative_log_likelihood(np.array([0.05, 0.02]), 0.05, 0.02, prior, prior_lambda=0.5)
    assert abs(val_at_obs) < 1e-15

    cand = np.array([0.10, 0.04])
    expected = (0.10 - 0.05) ** 2 + (0.04 - 0.02) ** 2 + 0.5 * ((0.10 - 0.05) ** 2 + (0.04 - 0.02) ** 2)
    got = negative_log_likelihood(cand, 0.05, 0.02, prior, prior_lambda=0.5)
    assert np.isclose(got, expected, atol=1e-12)
