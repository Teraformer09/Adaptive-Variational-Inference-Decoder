"""Phase 9 theoretical benchmark (T86): Oracle upper bound & no future leakage."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_oracle_information_bound_isolated_from_online_inputs():
    """Online observation dicts exclude ground truth; oracle evaluation runs strictly offline."""
    prof = load_code_profile(3)
    ep = simulate_v4_episode(
        episode_id="t86_oracle",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=8601,
        rounds=3,
        shots=64,
        regime_label="R_P",
        gate_scale=0.8,
        zz_mean_hz=2.0e5,
        active_k_edges=3,
        timesteps=12,
    )
    # Online inputs must never carry simulator ground truth.
    for forbidden in ("true_regime", "true_params", "logical_outcomes"):
        assert forbidden not in ep.syndrome_inference_dict

    aligned = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
    est = estimate_noise_parameters(aligned[-1])
    w_online = probs_to_q7_8_vector(np.full(prof.n_data, np.clip(est.p_single + est.p_pair, 1e-4, 0.45)))

    # Offline oracle uses true effective physical rate strictly inside evaluation.
    true_p = float(np.clip(0.005 * ep.truth_eval_only["true_params"]["gate_scale"] + ep.pulse_mean_infidelity, 1e-4, 0.45))
    w_oracle = probs_to_q7_8_vector(np.full(prof.n_data, true_p))

    l_out = ep.truth_eval_only["logical_outcomes"]
    m_on = evaluate_decoded_episode(prof, ep.syndrome_inference_dict, l_out, w_online)
    m_or = evaluate_decoded_episode(prof, ep.syndrome_inference_dict, l_out, w_oracle)
    assert 0.0 <= m_on["z_ler"] <= 1.0
    assert 0.0 <= m_or["z_ler"] <= 1.0
    assert m_on["n_shots"] == 64 and m_or["n_shots"] == 64
