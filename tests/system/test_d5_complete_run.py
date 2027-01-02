"""Phase 9 system test (T88): Complete d=5 software-only path (25 data, 24 checks)."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import align_episode_observations
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D5 = "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d5_complete_software_run():
    prof = load_code_profile(5)
    assert prof.n_data == 25 and prof.n_x_checks == 12 and prof.n_z_checks == 12
    ep = simulate_v4_episode(
        episode_id="t88_d5_sys",
        distance=5,
        calibration_json=CAL_D5,
        master_seed=8801,
        rounds=2,
        shots=32,
        regime_label="R_P",
        zz_mean_hz=1.2e5,
        active_k_edges=3,
        timesteps=10,
    )
    assert ep.double_counting_verified is True
    assert ep.distance == 5

    g = build_graph_observation(prof, ep.syndrome_inference_dict, ep.control_summary_by_round.get(0), round_index=0)
    assert len(g.node_ids) == 25 + 12 + 12
    assert g.node_features.shape == (49, 6)
    assert np.all(np.isfinite(g.node_features))

    aligned = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
    est = estimate_noise_parameters(aligned[-1])
    bank = ShadowBankManager(probs_to_q7_8_vector(np.full(25, 0.01)))
    committed, weights = propose_and_commit_weights(est, bank, 25, confidence=0.8)
    assert committed is True and weights.shape == (25,)

    metrics = evaluate_decoded_episode(prof, ep.syndrome_inference_dict, ep.truth_eval_only["logical_outcomes"], weights)
    assert metrics["n_shots"] == 32
    assert 0.0 <= metrics["z_ler"] <= 1.0
