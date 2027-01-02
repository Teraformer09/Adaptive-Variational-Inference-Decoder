"""Statistical Analysis Utilities (Wilson 95% CI, paired mean difference)."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np


def wilson_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    d = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def summarize_paired_rates(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = b - a
    return {
        "n_independent_units": int(len(a)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_b_minus_a": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1) if len(diff) > 1 else 0.0),
    }
