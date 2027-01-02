"""T28 — Gradient correctness verified against central finite differences."""

import numpy as np

from avid.layer2.estimation.likelihood_model import negative_log_likelihood


def test_nll_analytic_gradient_matches_finite_differences() -> None:
    prior = np.array([0.02, 0.01])
    obs_s, obs_p = 0.08, 0.03
    lam, ws, wp = 0.4, 1.2, 0.8
    x = np.array([0.06, 0.025])
    eps = 1e-6

    grad_analytic = np.array([
        2.0 * ws * (x[0] - obs_s) + 2.0 * lam * (x[0] - prior[0]),
        2.0 * wp * (x[1] - obs_p) + 2.0 * lam * (x[1] - prior[1]),
    ])
    grad_fd = np.zeros(2)
    for i in range(2):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        fp = negative_log_likelihood(xp, obs_s, obs_p, prior, prior_lambda=lam, mode_weight_single=ws, mode_weight_pair=wp)
        fm = negative_log_likelihood(xm, obs_s, obs_p, prior, prior_lambda=lam, mode_weight_single=ws, mode_weight_pair=wp)
        grad_fd[i] = (fp - fm) / (2.0 * eps)
    assert np.allclose(grad_analytic, grad_fd, atol=1e-7)
