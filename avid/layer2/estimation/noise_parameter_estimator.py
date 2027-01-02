"""
Control-Conditioned Noise Parameter Estimator (AVID V4 — Layer 2B).

Estimates [p_single, p_pair] + uncertainty + mechanism probabilities over
{R_S, R_P, R_B} from aligned syndrome and optional control observations.
NEVER reads hidden simulator ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from avid.layer2.estimation.lbfgs_optimizer import optimize_bounded_lbfgs
from avid.layer2.estimation.likelihood_model import negative_log_likelihood
from avid.layer2.estimation.uncertainty_estimator import bernoulli_posterior_std
from avid.layer2.observation.observation_aligner import AlignedRoundObservation


@dataclass(frozen=True)
class NoiseEstimateResult:
    p_single: float
    p_pair: float
    std_single: float
    std_pair: float
    regime_probs: Dict[str, float]
    predicted_regime: str
    used_control_context: bool
    loss: float


def estimate_noise_parameters(
    obs: AlignedRoundObservation,
    *,
    prior_single: float = 0.01,
    prior_pair: float = 0.005,
    action_mode: str = "a_M_mixed_model",
    n_eff: float = 64.0,
) -> NoiseEstimateResult:
    det_x = float(obs.syndrome_features[2])
    det_z = float(obs.syndrome_features[3])
    mean_det = 0.5 * (det_x + det_z)

    # Control-informed split: delivered/commanded ratio deviation + overlap fraction
    # only alter conditioning when control_valid == 1.0 (otherwise safe syndrome-only fallback!)
    use_ctrl = obs.control_valid > 0.5
    if use_ctrl:
        ov_frac = float(obs.control_features[2])
        amp_dev = abs(float(obs.control_features[4]) - 1.0)
        pair_prior_shift = float(np.clip(0.35 * ov_frac + 1.2 * amp_dev, 0.0, 0.85))
    else:
        pair_prior_shift = 0.5

    obs_pair = float(np.clip(mean_det * pair_prior_shift, 1.0e-5, 0.49))
    obs_single = float(np.clip(mean_det * (1.0 - pair_prior_shift), 1.0e-5, 0.49))

    w_s, w_p, lam = 1.0, 1.0, 0.35
    if action_mode == "a_S_single_emphasis":
        w_s, w_p, lam = 1.5, 0.4, 0.25
    elif action_mode == "a_P_pair_emphasis":
        w_s, w_p, lam = 0.4, 1.5, 0.25
    elif action_mode == "a_H_conservative_hold":
        w_s, w_p, lam = 0.2, 0.2, 2.0
    elif action_mode == "a_B_burst_response":
        w_s, w_p, lam = 1.2, 1.2, 0.08

    prior = np.array([prior_single, prior_pair], dtype=float)
    fitted, loss = optimize_bounded_lbfgs(
        lambda x: negative_log_likelihood(
            x, obs_single, obs_pair, prior, prior_lambda=lam, mode_weight_single=w_s, mode_weight_pair=w_p
        ),
        prior,
    )
    ps, pp = float(fitted[0]), float(fitted[1])

    # Softmax mechanism scores over R_S, R_P, R_B
    s_burst = 12.0 * (mean_det - 0.14)
    s_pair = 8.0 * (pp - ps) + (1.5 if (use_ctrl and obs.control_features[2] > 0.2) else 0.0)
    s_single = 8.0 * (ps - pp)
    logits = np.array([s_single, s_pair, s_burst], dtype=float)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    reg_probs = {"R_S": float(probs[0]), "R_P": float(probs[1]), "R_B": float(probs[2])}
    pred_reg = max(reg_probs, key=reg_probs.get)

    return NoiseEstimateResult(
        p_single=ps,
        p_pair=pp,
        std_single=bernoulli_posterior_std(ps, n_eff),
        std_pair=bernoulli_posterior_std(pp, n_eff),
        regime_probs=reg_probs,
        predicted_regime=pred_reg,
        used_control_context=use_ctrl,
        loss=loss,
    )
