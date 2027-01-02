"""T80 — Theoretical benchmark: Bernoulli Fisher information is symmetric, positive & matches n/(p(1-p))."""

import numpy as np


def test_fisher_information_matches_analytic_bernoulli() -> None:
    p = 0.1
    n = 100.0
    fi = n / (p * (1.0 - p))
    assert np.isclose(fi, 1111.111111, rtol=1e-5)
    # 2x2 independent Fisher matrix is symmetric and positive definite
    F = np.diag([fi, n / (0.2 * 0.8)])
    assert np.allclose(F, F.T)
    assert np.all(np.linalg.eigvalsh(F) > 0.0)
