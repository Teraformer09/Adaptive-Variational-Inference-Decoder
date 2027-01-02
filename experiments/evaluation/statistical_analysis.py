"""Statistical Analysis Utilities (Wilson 95% CI, paired tests, bootstrap CI, Holm-Bonferroni)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def wilson_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    d = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - confidence)
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def summarize_paired_rates(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    seed: int = 2026,
) -> Dict[str, float]:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape: {a.shape} vs {b.shape}")
    diff = b - a
    n = int(len(a))
    std_diff = float(diff.std(ddof=1) if n > 1 else 0.0)
    ci_lo, ci_hi = bootstrap_mean_ci(diff, seed=seed)
    if n >= 2 and std_diff > 0.0:
        t_stat, t_p = stats.ttest_rel(b, a)
        t_p_val = float(t_p)
        t_stat_val = float(t_stat)
    else:
        t_stat_val = 0.0
        t_p_val = 1.0
    if n >= 1 and np.any(diff != 0.0):
        try:
            w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox")
            w_stat_val, w_p_val = float(w_stat), float(w_p)
        except ValueError:
            w_stat_val, w_p_val = 0.0, 1.0
    else:
        w_stat_val, w_p_val = 0.0, 1.0
    return {
        "n_independent_units": n,
        "mean_a": float(a.mean()) if n else 0.0,
        "mean_b": float(b.mean()) if n else 0.0,
        "mean_diff_b_minus_a": float(diff.mean()) if n else 0.0,
        "std_diff": std_diff,
        "diff_ci95_low": ci_lo,
        "diff_ci95_high": ci_hi,
        "paired_t_stat": t_stat_val,
        "paired_t_pvalue": t_p_val,
        "wilcoxon_stat": w_stat_val,
        "wilcoxon_pvalue": w_p_val,
    }


def tost_equivalence_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    margin: float,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Two One-Sided Tests (TOST) equivalence procedure for paired differences b - a.

    Declares practical equivalence only when both one-sided tests reject outside [-margin, +margin].
    """
    if margin <= 0.0 or not np.isfinite(margin):
        raise ValueError(f"Equivalence margin must be finite and > 0, got {margin!r}")
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("TOST requires paired arrays of matching shape with n >= 2")
    diff = b - a
    mean_d = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(diff.size))
    if se == 0.0:
        # Degenerate zero variance: do not treat zero-width sample variance as proof of equivalence!
        return {
            "equivalent": False,
            "mean_diff": mean_d,
            "margin": float(margin),
            "p_low": 1.0,
            "p_high": 1.0,
            "p_tost": 1.0,
            "note": "zero_variance_cannot_claim_tost_equivalence",
        }
    df = diff.size - 1
    p_low = float(1.0 - stats.t.cdf((mean_d + margin) / se, df=df))
    p_high = float(stats.t.cdf((mean_d - margin) / se, df=df))
    p_tost = max(p_low, p_high)
    return {
        "equivalent": bool(p_tost < alpha),
        "mean_diff": mean_d,
        "margin": float(margin),
        "p_low": p_low,
        "p_high": p_high,
        "p_tost": p_tost,
        "note": "ok",
    }
