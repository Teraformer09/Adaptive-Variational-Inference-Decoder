"""Phase 10 statistical test (T101): Analytical paired sample-size / power estimation."""

from __future__ import annotations

import math

from scipy import stats


def _paired_n_for_power(delta: float, sigma_diff: float, alpha: float = 0.05, power: float = 0.80) -> int:
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    return int(math.ceil(((z_a + z_b) * sigma_diff / delta) ** 2))


def test_power_analysis_monotonic_in_effect_and_variance():
    n_large_eff = _paired_n_for_power(delta=0.05, sigma_diff=0.05)
    n_small_eff = _paired_n_for_power(delta=0.02, sigma_diff=0.05)
    n_hi_var = _paired_n_for_power(delta=0.05, sigma_diff=0.10)
    assert n_large_eff >= 8
    assert n_small_eff > n_large_eff
    assert n_hi_var > n_large_eff
