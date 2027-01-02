"""V4.2 system test (§19.4): Adaptive decoder performance matrix & TOST equivalence guard."""

from __future__ import annotations

import numpy as np

from experiments.evaluation.power_analysis import bootstrap_paired_power, estimate_required_seeds
from experiments.evaluation.statistical_analysis import tost_equivalence_test


def test_performance_matrix_power_and_tost_guard():
    # Zero variance must NOT falsely prove TOST equivalence!
    z = np.full(10, 0.15)
    tost_z = tost_equivalence_test(z, z, margin=0.02)
    assert tost_z["equivalent"] is False
    assert tost_z["note"] == "zero_variance_cannot_claim_tost_equivalence"

    # Tight non-zero paired noise around 0 rejects outside [-0.05, +0.05]
    rng = np.random.default_rng(1940)
    a = rng.normal(0.10, 0.02, size=40)
    b = a + rng.normal(0.0, 0.005, size=40)
    tost_ok = tost_equivalence_test(a, b, margin=0.05)
    assert tost_ok["equivalent"] is True

    pw = estimate_required_seeds(target_effect=0.03, paired_std=0.04, n_comparisons=5)
    assert pw["required_independent_seeds"] >= 10
    bpw = bootstrap_paired_power(true_delta=0.03, paired_std=0.04, n_seeds=pw["required_independent_seeds"], n_sim=100, seed=1941)
    assert 0.0 <= bpw["estimated_power"] <= 1.0
