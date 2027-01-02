"""Phase 9 theoretical benchmark (T85): Regime switching & estimator response across S->B->S."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from experiments.evaluation.adaptation_metrics import summarize_commit_log
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_regime_switching_shifts_estimated_rates_and_recovers():
    """Estimated noise rate increases during burst relative to stationary and falls back after recovery."""
    specs = [
        ("R_S_pre", 1.0, 1.0, 0.0, 8501),
        ("R_B_burst", 4.0, 2.5, 3.0e5, 8502),
        ("R_S_post", 1.0, 1.0, 0.0, 8503),
    ]
    rates = []
    bank = ShadowBankManager(probs_to_q7_8_vector(np.full(9, 0.01)))
    for lbl, gs, rs, zz, sd in specs:
        ep = simulate_v4_episode(
            episode_id=f"t85_{lbl}",
            distance=3,
            calibration_json=CAL_D3,
            master_seed=sd,
            rounds=3,
            shots=64,
            regime_label=lbl[:3],
            gate_scale=gs,
            readout_scale=rs,
            zz_mean_hz=zz,
            active_k_edges=3,
            timesteps=12,
        )
        obs = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)[-1]
        est = estimate_noise_parameters(obs, action_mode="a_M_mixed_model")
        propose_and_commit_weights(est, bank, 9, confidence=0.85, action_mode="a_M_mixed_model")
        rates.append(est.p_single + est.p_pair)

    assert rates[1] > rates[0]
    assert rates[2] < rates[1]
    summary = summarize_commit_log(bank.commit_log)
    assert summary["n_committed"] >= 1
    assert summary["n_proposals"] == 3
