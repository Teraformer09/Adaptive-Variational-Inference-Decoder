"""Phase 10 statistical test (T100): Absolute pp vs relative percent effect size & zero baseline."""

from __future__ import annotations

import numpy as np

from experiments.evaluation.statistical_analysis import summarize_paired_rates


def test_effect_size_absolute_and_zero_baseline_safe():
    a = np.array([0.10, 0.12, 0.08, 0.10])
    b = np.array([0.07, 0.09, 0.05, 0.07])
    res = summarize_paired_rates(a, b, seed=10001)
    abs_diff_pp = (res["mean_b"] - res["mean_a"]) * 100.0
    rel_pct = 100.0 * (res["mean_b"] - res["mean_a"]) / res["mean_a"]
    assert abs(abs_diff_pp - (-3.0)) < 1e-9
    assert abs(rel_pct - (-30.0)) < 1e-9

    zero = np.zeros(5)
    rz = summarize_paired_rates(zero, zero, seed=10002)
    assert rz["mean_diff_b_minus_a"] == 0.0
    assert rz["paired_t_pvalue"] == 1.0
