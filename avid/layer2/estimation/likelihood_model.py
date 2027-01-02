"""Independent Syndrome, Control & Joint Noise Likelihood Models (AVID V4.2)."""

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
    """Legacy bounded MAP objective over [p_single, p_pair] preserved for compatibility."""
    p_s = float(np.clip(params[0], 1.0e-5, 0.49))
    p_p = float(np.clip(params[1], 1.0e-5, 0.49))
    data_loss = (
        mode_weight_single * (p_s - obs_single_rate) ** 2
        + mode_weight_pair * (p_p - obs_pair_rate) ** 2
    )
    reg = prior_lambda * float(np.sum((params - prior_mean) ** 2))
    return float(data_loss + reg)


def syndrome_nll(
    p_single: float,
    p_pair: float,
    obs_det_rate: float,
    obs_pair_corr: float,
    *,
    n_shots: float = 64.0,
) -> float:
    """Gaussian-approximated Bernoulli detection likelihood + spatial correlation term."""
    ps = float(np.clip(p_single, 1.0e-5, 0.49))
    pp = float(np.clip(p_pair, 1.0e-5, 0.49))
    pred_det = float(np.clip(ps + 2.0 * (1.0 - ps) * pp, 1.0e-5, 0.999))
    var = max(pred_det * (1.0 - pred_det) / max(n_shots, 1.0), 1.0e-5)
    det_term = 0.5 * ((obs_det_rate - pred_det) ** 2) / var
    # Pair correlation signature grows with pp relative to ps + pp
    pred_corr = float(np.clip(pp / (ps + pp + 1.0e-4), 0.0, 1.0)) * 0.35
    corr_term = 8.0 * ((max(obs_pair_corr, 0.0) - pred_corr) ** 2)
    return float(det_term + corr_term)


def control_nll(
    p_pair: float,
    overlap_fraction: float,
    cmd_delivery_deviation: float,
    zz_est_hz: float = 0.0,
    *,
    has_zz: bool = False,
) -> float:
    """Independent control-telemetry likelihood over pair-interaction rate (ZERO syndrome input!)."""
    pp = float(np.clip(p_pair, 1.0e-5, 0.49))
    if has_zz:
        # Scale physical ZZ coupling Hz linearly into expected weak-pair probability proxy.
        target_p = float(np.clip(zz_est_hz / 4.0e6, 0.0, 0.25))
        return float(120.0 * (pp - target_p) ** 2)
    # Only large amplitude deviation beyond typical Gaussian jitter (>0.08) + overlap signal pair coupling.
    eff_dev = max(0.0, float(cmd_delivery_deviation) - 0.08)
    target_p = float(np.clip(0.015 * float(overlap_fraction) + 0.12 * eff_dev, 0.0, 0.25))
    return float(60.0 * (pp - target_p) ** 2)


def joint_nll(
    p_single: float,
    p_pair: float,
    obs_det_rate: float,
    obs_pair_corr: float,
    overlap_fraction: float,
    cmd_delivery_deviation: float,
    *,
    prior_single: float = 0.01,
    prior_pair: float = 0.005,
    prior_lambda: float = 2.0,
    zz_est_hz: float = 0.0,
    has_zz: bool = False,
    control_weight: float = 0.35,
    n_shots: float = 64.0,
) -> float:
    """Joint MAP negative log-likelihood combining independent syndrome and control terms."""
    s_term = syndrome_nll(p_single, p_pair, obs_det_rate, obs_pair_corr, n_shots=n_shots)
    c_term = control_weight * control_nll(p_pair, overlap_fraction, cmd_delivery_deviation, zz_est_hz, has_zz=has_zz)
    reg = prior_lambda * ((p_single - prior_single) ** 2 + (p_pair - prior_pair) ** 2)
    return float(s_term + c_term + reg)
