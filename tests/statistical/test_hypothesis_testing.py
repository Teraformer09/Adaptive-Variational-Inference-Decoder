"""Phase 10 statistical test (T98): Paired hypothesis tests under null and clear shift."""

from __future__ import annotations

import numpy as np

from experiments.evaluation.statistical_analysis import summarize_paired_rates


def test_paired_tests_detect_shift_and_preserve_null():
    rng = np.random.default_rng(9801)
    a_null = rng.normal(0.05, 0.01, size=30)
    b_null = a_null + rng.normal(0.0, 0.005, size=30)
    res_null = summarize_paired_rates(a_null, b_null, seed=9802)
    assert res_null["n_independent_units"] == 30
    assert res_null["paired_t_pvalue"] > 0.01

    a_sig = rng.normal(0.05, 0.01, size=30)
    b_sig = a_sig + 0.03 + rng.normal(0.0, 0.005, size=30)
    res_sig = summarize_paired_rates(a_sig, b_sig, seed=9803)
    assert res_sig["mean_diff_b_minus_a"] > 0.02
    assert res_sig["paired_t_pvalue"] < 1e-4
    assert res_sig["wilcoxon_pvalue"] < 1e-4
