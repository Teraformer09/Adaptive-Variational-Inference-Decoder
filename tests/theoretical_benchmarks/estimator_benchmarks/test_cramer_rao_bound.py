"""T81 — Theoretical benchmark: sample-mean variance achieves Bernoulli Cramér-Rao lower bound."""

import numpy as np


def test_sample_mean_achieves_cramer_rao_bound() -> None:
    rng = np.random.default_rng(2027)
    p = 0.15
    n = 200
    estimates = rng.binomial(n, p, size=1000) / n
    emp_var = float(np.var(estimates, ddof=1))
    crlb = p * (1.0 - p) / n
    # Empirical variance should match CRLB within Monte Carlo tolerance
    assert 0.75 * crlb <= emp_var <= 1.25 * crlb
