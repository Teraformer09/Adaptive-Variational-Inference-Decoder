"""T30 — Uncertainty calibration: 95% normal interval achieves calibrated coverage."""

import numpy as np

from avid.layer2.estimation.uncertainty_estimator import bernoulli_posterior_std


def test_bernoulli_uncertainty_interval_coverage() -> None:
    rng = np.random.default_rng(2027)
    p_true = 0.2
    n_eff = 200
    trials = 400
    covered = 0
    for _ in range(trials):
        p_hat = float(rng.binomial(n_eff, p_true) / n_eff)
        sd = bernoulli_posterior_std(p_hat, n_eff)
        if abs(p_hat - p_true) <= 1.96 * sd:
            covered += 1
    cov = covered / trials
    assert 0.90 <= cov <= 0.99
