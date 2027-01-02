"""Control-Conditioned Bernoulli/Pair Noise Likelihood Model (AVID V4 — Layer 2B)."""

from __future__ import annotations

import numpy as np


def negative_log_likelihood(
    params: np.ndarray,
    obs_single_rate: float,
    obs_pair_rate: float,
    prior_mean: np.ndarray,
    *,
    prior_lambda: float = 0.5,
    mode_weight_single: float = 1.0,
    mode_weight_pair: float = 1.0,
) -> float:
    """
    Bounded smooth MAP objective over [p_single, p_pair]:
      expected syndrome marginal ≈ p_single + 2*(1-p_single)*p_pair (XOR approximation)
      plus L2 prior tether controlled by strategy mode weights.
    """
    p_s = float(np.clip(params[0], 1.0e-5, 0.49))
    p_p = float(np.clip(params[1], 1.0e-5, 0.49))
    data_loss = (
        mode_weight_single * (p_s - obs_single_rate) ** 2
        + mode_weight_pair * (p_p - obs_pair_rate) ** 2
    )
    reg = prior_lambda * float(np.sum((params - prior_mean) ** 2))
    return float(data_loss + reg)
