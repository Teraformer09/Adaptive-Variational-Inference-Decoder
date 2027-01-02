"""Analytical & Bootstrap Paired Power Analysis (AVID V4.2)."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy import stats


def estimate_required_seeds(
    *,
    target_effect: float,
    paired_std: float,
    alpha: float = 0.05,
    n_comparisons: int = 1,
    power: float = 0.80,
) -> Dict[str, object]:
    """Compute required independent master seeds with Bonferroni-adjusted alpha."""
    if target_effect <= 0.0 or not np.isfinite(target_effect):
        raise ValueError(f"target_effect must be finite and > 0, got {target_effect!r}")
    if paired_std < 0.0 or not np.isfinite(paired_std):
        raise ValueError(f"paired_std must be finite and >= 0, got {paired_std!r}")
    if n_comparisons < 1:
        raise ValueError("n_comparisons must be >= 1")
    adj_alpha = float(alpha) / float(n_comparisons)
    z_a = float(stats.norm.ppf(1.0 - adj_alpha / 2.0))
    z_b = float(stats.norm.ppf(power))
    n_req = 2 if paired_std == 0.0 else max(2, int(math.ceil(((z_a + z_b) * paired_std / target_effect) ** 2)))
    return {
        "target_effect": float(target_effect),
        "paired_std": float(paired_std),
        "alpha": float(alpha),
        "n_comparisons": int(n_comparisons),
        "adjusted_alpha": adj_alpha,
        "target_power": float(power),
        "required_independent_seeds": int(n_req),
    }


def bootstrap_paired_power(
    *,
    true_delta: float,
    paired_std: float,
    n_seeds: int,
    alpha: float = 0.05,
    n_sim: int = 400,
    seed: int = 2026,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    rejects = 0
    for _ in range(n_sim):
        diffs = rng.normal(loc=true_delta, scale=paired_std, size=n_seeds)
        if np.std(diffs, ddof=1) == 0.0:
            p = 0.0 if np.mean(diffs) != 0.0 else 1.0
        else:
            _, p = stats.ttest_1samp(diffs, 0.0)
        if float(p) < alpha:
            rejects += 1
    return {"n_seeds": float(n_seeds), "estimated_power": float(rejects / n_sim), "alpha": float(alpha), "seed": float(seed)}
