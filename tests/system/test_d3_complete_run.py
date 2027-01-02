"""Phase 9 system test (T87): Complete d=3 end-to-end run with provenance."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_d3_complete_system_run():
    prof = load_code_profile(3)
    assert prof.n_data == 9 and prof.n_x_checks == 4 and prof.n_z_checks == 4
    ep = simulate_v4_episode(
        episode_id="t87_d3_sys",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=8701,
        rounds=3,
        shots=64,
        regime_label="R_P",
        zz_mean_hz=1.6e5,
        active_k_edges=3,
        timesteps=12,
    )
    assert ep.double_counting_verified is True
    assert ep.sync_stats["matched_rounds"] == 3
    assert len(ep.provenance["code_profile_hash"]) == 64

    aligned = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
    est = estimate_noise_parameters(aligned[-1])
    bank = ShadowBankManager(probs_to_q7_8_vector(np.full(9, 0.01)))
    committed, weights = propose_and_commit_weights(est, bank, 9, confidence=0.8)
    assert committed is True

    metrics = evaluate_decoded_episode(prof, ep.syndrome_inference_dict, ep.truth_eval_only["logical_outcomes"], weights)
    assert metrics["n_shots"] == 64
    assert 0.0 <= metrics["z_ler"] <= 1.0
    assert 0.0 <= metrics["x_ler"] <= 1.0
