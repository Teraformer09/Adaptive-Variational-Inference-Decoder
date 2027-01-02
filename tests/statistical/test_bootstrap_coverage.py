"""Phase 10 statistical test (T97): Bootstrap 95% CI coverage on known distribution."""

from __future__ import annotations

import numpy as np

from experiments.evaluation.statistical_analysis import bootstrap_mean_ci


def test_bootstrap_ci_nominal_coverage():
    rng = np.random.default_rng(9701)
    true_mu = 2.5
    covered = 0
    n_rep = 120
    for i in range(n_rep):
        sample = rng.normal(loc=true_mu, scale=1.0, size=30)
        lo, hi = bootstrap_mean_ci(sample, confidence=0.95, n_boot=400, seed=9800 + i)
        if lo <= true_mu <= hi:
            covered += 1
    cov = covered / n_rep
    assert 0.85 <= cov <= 1.0
