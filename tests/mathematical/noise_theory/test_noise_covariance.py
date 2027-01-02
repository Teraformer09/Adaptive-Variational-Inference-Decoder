"""T24 — Empirical noise covariance symmetry, PSD property & correlated vs independent limits."""

import numpy as np


def test_empirical_covariance_is_symmetric_and_psd() -> None:
    rng = np.random.default_rng(2027)
    n = 4000
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    # Construct correlated pair (0.7 shared + independent)
    data = np.vstack([a, 0.7 * a + np.sqrt(1 - 0.49) * b, rng.normal(size=n)])
    cov = np.cov(data)
    assert np.allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)
    assert abs(cov[0, 1] - 0.7) < 0.05
    assert abs(cov[0, 2]) < 0.05
