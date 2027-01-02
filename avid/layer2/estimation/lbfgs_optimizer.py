"""Bounded L-BFGS-B Noise Parameter Optimizer (AVID V4 — Layer 2B)."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
from scipy.optimize import minimize


def optimize_bounded_lbfgs(
    objective: Callable[[np.ndarray], float],
    x0: np.ndarray,
    *,
    lower: float = 1.0e-5,
    upper: float = 0.49,
    maxiter: int = 25,
) -> Tuple[np.ndarray, float]:
    bounds = [(lower, upper)] * len(x0)
    res = minimize(objective, np.clip(x0, lower, upper), method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
    return np.clip(res.x, lower, upper), float(res.fun)
