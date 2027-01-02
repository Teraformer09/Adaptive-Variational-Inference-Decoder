"""Phase 9 system test (T92): Correlated ZZ/XX/XZ crosstalk end-to-end."""

from __future__ import annotations

from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.simulation_orchestrator import simulate_v4_episode
import numpy as np

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_correlated_crosstalk_zz_xx_xz_runs_cleanly_without_double_counting():
    prof = load_code_profile(3)
    ep = simulate_v4_episode(
        episode_id="t92_xtalk",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=9201,
        rounds=3,
        shots=64,
        regime_label="R_P",
        zz_mean_hz=2.0e5,
        xx_mean_hz=4.0e4,
        xz_mean_hz=2.0e4,
        active_k_edges=4,
        timesteps=14,
    )
    assert ep.double_counting_verified is True
    assert ep.pulse_mean_infidelity > 0.0
    w = probs_to_q7_8_vector(np.full(prof.n_data, 0.02))
    metrics = evaluate_decoded_episode(prof, ep.syndrome_inference_dict, ep.truth_eval_only["logical_outcomes"], w)
    assert metrics["n_shots"] == 64
    assert 0.0 <= metrics["z_ler"] <= 1.0
