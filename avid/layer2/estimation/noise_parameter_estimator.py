"""
Control-Conditioned Noise Parameter & Structured NoiseBelief Estimator (AVID V4.2).

Preserves legacy `estimate_noise_parameters()` while adding `estimate_noise_belief()`
returning an immutable per-qubit/per-pair `NoiseBelief` with independent
syndrome-only, control-only, and joint modes.
NEVER reads hidden simulator ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import ControlFeatures
from avid.layer2.estimation.lbfgs_optimizer import optimize_bounded_lbfgs
from avid.layer2.estimation.likelihood_model import control_nll, joint_nll, negative_log_likelihood, syndrome_nll
from avid.layer2.estimation.noise_belief import NoiseBelief
from avid.layer2.estimation.syndrome_feature_extractor import SyndromeFeatures
from avid.layer2.estimation.uncertainty_estimator import bernoulli_posterior_std
from avid.layer2.observation.observation_aligner import AlignedRoundObservation
from simulation.reference.code_model.code_registry import CodeProfile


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

    use_ctrl = obs.control_valid > 0.5
    if use_ctrl:
        ov_frac = float(obs.control_features[2])
        amp_dev = max(0.0, abs(float(obs.control_features[4]) - 1.0) - 0.08)
        pair_prior_shift = float(np.clip(0.25 * ov_frac + 0.9 * amp_dev, 0.0, 0.70))
    else:
        pair_prior_shift = 0.3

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

    s_burst = 12.0 * (mean_det - 0.14)
    s_pair = 8.0 * (pp - ps) + (1.0 if (use_ctrl and obs.control_features[2] > 0.25) else 0.0)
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
        loss=float(loss),
    )


def estimate_noise_belief(
    profile: CodeProfile,
    registry: PairEdgeRegistry,
    *,
    syndrome_features: Optional[SyndromeFeatures] = None,
    control_features: Optional[ControlFeatures] = None,
    mode: str = "joint",
    round_index: int = 0,
    window_id: str = "default",
    prior_single: float = 0.01,
    prior_pair: float = 0.005,
    n_shots: float = 64.0,
) -> Tuple[NoiseBelief, Dict[str, object]]:
    """Structured V4.2 estimator producing spatially differentiated NoiseBelief.

    Modes:
      - 'syndrome_only': ignores control_features completely
      - 'control_only': ignores syndrome_features completely (no syndrome leakage!)
      - 'joint': combines independent syndrome and control likelihoods
    """
    if mode not in ("syndrome_only", "control_only", "joint"):
        raise ValueError(f"Unsupported estimator mode {mode!r}")

    has_syn = syndrome_features is not None and syndrome_features.validity.get("syndrome_present", False)
    has_ctrl = control_features is not None and control_features.validity.get("telemetry_present", False)
    use_syn = mode in ("syndrome_only", "joint") and has_syn
    use_ctrl = mode in ("control_only", "joint") and has_ctrl
    if not use_syn and not use_ctrl:
        raise ValueError(f"Estimator mode {mode!r} has no valid input stream available")

    streams_used = []
    if use_syn:
        streams_used.append("syndrome")
    if use_ctrl:
        streams_used.append("control")

    obs_det = 0.5 * (syndrome_features.mean_x_det + syndrome_features.mean_z_det) if use_syn else prior_single
    obs_corr = 0.5 * (syndrome_features.mean_pair_corr_x + syndrome_features.mean_pair_corr_z) if use_syn else 0.0
    ov_frac = control_features.overlap_fraction if use_ctrl else 0.0
    amp_dev = control_features.cmd_delivery_deviation if use_ctrl else 0.0
    zz_hz = control_features.zz_est_hz if use_ctrl else 0.0
    has_zz = control_features.validity.get("coupling_zz_present", False) if use_ctrl else False

    prior = np.array([prior_single, prior_pair], dtype=np.float64)
    if mode == "control_only":
        fitted, loss = optimize_bounded_lbfgs(
            lambda x: control_nll(x[1], ov_frac, amp_dev, zz_hz, has_zz=has_zz) + 2.0 * (x[0] - prior_single) ** 2,
            prior,
        )
        ps = float(prior_single)  # Control alone cannot identify single-qubit readout/depol base rate.
        pp = float(fitted[1])
        identifiable = bool(has_zz or ov_frac > 0.1 or amp_dev > 0.08)
    elif mode == "syndrome_only":
        fitted, loss = optimize_bounded_lbfgs(
            lambda x: syndrome_nll(x[0], x[1], obs_det, obs_corr, n_shots=n_shots) + 2.0 * float(np.sum((x - prior) ** 2)),
            prior,
        )
        ps, pp = float(fitted[0]), float(fitted[1])
        # Syndrome alone weakly identifies pair vs single when correlation is low.
        identifiable = bool(abs(obs_corr) > 0.08)
    else:
        fitted, loss = optimize_bounded_lbfgs(
            lambda x: joint_nll(
                x[0],
                x[1],
                obs_det,
                obs_corr,
                ov_frac,
                amp_dev,
                prior_single=prior_single,
                prior_pair=prior_pair,
                zz_est_hz=zz_hz,
                has_zz=has_zz,
                n_shots=n_shots,
            ),
            prior,
        )
        ps, pp = float(fitted[0]), float(fitted[1])
        identifiable = bool(use_syn and use_ctrl)

    if not np.isfinite(ps) or not np.isfinite(pp) or not np.isfinite(loss):
        raise RuntimeError("NoiseBelief estimator produced non-finite values")

    # Project per-check detection rates spatially back onto incident data qubits!
    n_data = profile.n_data
    p_x = np.full(n_data, np.clip(ps, 1.0e-5, 0.49), dtype=np.float64)
    p_z = np.full(n_data, np.clip(ps, 1.0e-5, 0.49), dtype=np.float64)
    if use_syn and syndrome_features.z_check_rates.size == profile.n_z_checks:
        mean_z = max(float(syndrome_features.z_check_rates.mean()), 1.0e-5)
        for q in range(n_data):
            inc = [c for c, supp in enumerate(profile.code.z_check_supports) if q in supp]
            if inc:
                ratio = float(np.mean(syndrome_features.z_check_rates[inc])) / mean_z
                p_x[q] = float(np.clip(ps * np.clip(ratio, 0.3, 3.5), 1.0e-5, 0.49))
    if use_syn and syndrome_features.x_check_rates.size == profile.n_x_checks:
        mean_x = max(float(syndrome_features.x_check_rates.mean()), 1.0e-5)
        for q in range(n_data):
            inc = [c for c, supp in enumerate(profile.code.x_check_supports) if q in supp]
            if inc:
                ratio = float(np.mean(syndrome_features.x_check_rates[inc])) / mean_x
                p_z[q] = float(np.clip(ps * np.clip(ratio, 0.3, 3.5), 1.0e-5, 0.49))

    # Populate canonical pair maps strictly on registry edges (only when correlation/control evidence exists!).
    p_zz_pair: Dict[Tuple[int, int], float] = {}
    p_xx_pair: Dict[Tuple[int, int], float] = {}
    p_xz_pair: Dict[Tuple[int, int], float] = {}
    for u, v in registry.pairs:
        edge_scale = 1.0
        if use_syn and syndrome_features.x_check_rates.size == profile.n_x_checks:
            # Local weight modulated by incident X-check rates (for ZZ) and Z-check rates (for XX)
            inc_x = [c for c, supp in enumerate(profile.code.x_check_supports) if (u in supp or v in supp)]
            if inc_x:
                mx = max(float(syndrome_features.x_check_rates.mean()), 1.0e-5)
                edge_scale = float(np.clip(float(np.mean(syndrome_features.x_check_rates[inc_x])) / mx, 0.2, 3.0))
        if pp > 1.0e-4:
            p_zz_pair[(u, v)] = float(np.clip(pp * edge_scale, 0.0, 0.45))
            if use_ctrl and control_features.validity.get("coupling_xx_present", False):
                p_xx_pair[(u, v)] = float(np.clip(control_features.xx_est_hz / 4.0e6, 0.0, 0.45))
            if use_ctrl and control_features.validity.get("coupling_xz_present", False):
                p_xz_pair[(u, v)] = float(np.clip(control_features.xz_est_hz / 4.0e6, 0.0, 0.45))

    p_burst = float(np.clip(syndrome_features.burst_score * 2.0, 0.0, 1.0)) if use_syn else (
        float(np.clip(control_features.burst_activity, 0.0, 1.0)) if use_ctrl else 0.0
    )
    rho = float(np.clip(control_features.temporal_autocorr, -0.95, 0.95)) if use_ctrl else 0.0
    std_s = bernoulli_posterior_std(ps, n_shots)
    std_p = bernoulli_posterior_std(pp, n_shots)
    conf = float(np.clip(1.0 - 2.0 * (std_s + std_p), 0.1, 0.99)) if identifiable else 0.25

    belief = NoiseBelief(
        distance=profile.distance,
        profile_hash=profile.profile_hash,
        p_x_single=p_x,
        p_z_single=p_z,
        p_xx_pair=p_xx_pair,
        p_zz_pair=p_zz_pair,
        p_xz_pair=p_xz_pair,
        p_burst=p_burst,
        temporal_rho=rho,
        uncertainty={"std_single": std_s, "std_pair": std_p, "loss": float(loss)},
        round_index=int(round_index),
        confidence=conf,
        validity={"syndrome": use_syn, "control": use_ctrl, "identifiable": identifiable},
        window_id=window_id,
        streams_used=tuple(streams_used),
        identifiable=identifiable,
    )

    # Calibrated regime prediction: only assign R_P when pair evidence is genuinely strong!
    if use_syn and obs_det > 0.145:
        pred_reg = "R_B"
    elif (use_ctrl and has_zz and zz_hz > 5.0e4) or (pp > 0.025 and obs_corr > 0.08):
        pred_reg = "R_P"
    elif mode == "control_only" and (ov_frac > 0.18 or amp_dev > 0.10):
        pred_reg = "R_P"
    else:
        pred_reg = "R_S"

    diag = {
        "mode": mode,
        "loss": float(loss),
        "p_single_mean": ps,
        "p_pair_mean": pp,
        "predicted_regime": pred_reg,
        "identifiable": identifiable,
        "streams_used": list(streams_used),
        "obs_det_rate": float(obs_det),
        "obs_pair_corr": float(obs_corr),
        "control_overlap_fraction": float(ov_frac),
        "control_cmd_delivery_dev": float(amp_dev),
    }
    return belief, diag
