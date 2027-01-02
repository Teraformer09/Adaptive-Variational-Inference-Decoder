"""Posterior Uncertainty / Diagonal Fisher Estimator (AVID V4 — Layer 2B)."""

from __future__ import annotations

import numpy as np


def bernoulli_posterior_std(p: float, n_eff: float) -> float:
    pc = float(np.clip(p, 1.0e-5, 1.0 - 1.0e-5))
    return float(np.sqrt(pc * (1.0 - pc) / max(n_eff, 1.0)))
