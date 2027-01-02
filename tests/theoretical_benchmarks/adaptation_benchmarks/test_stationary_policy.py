"""Phase 9 theoretical benchmark (T84): Stationary policy stability & no spurious churn."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_stationary_policy_keeps_weights_bounded_and_hold_prevents_churn():
    """Under stationary noise, conservative hold makes zero commits and estimator weights stay tightly bounded."""
    ep = simulate_v4_episode(
        episode_id="t84_stationary",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=8401,
        rounds=4,
        shots=64,
        regime_label="R_S",
        gate_scale=1.0,
        readout_scale=1.0,
        zz_mean_hz=0.0,
    )
    aligned = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
    init_w = probs_to_q7_8_vector(np.full(9, 0.01))
    bank_hold = ShadowBankManager(init_w)
    bank_adapt = ShadowBankManager(init_w)

    prev_w = bank_adapt.active_weights
    diffs = []
    for obs in aligned:
        est = estimate_noise_parameters(obs, action_mode="a_H_conservative_hold")
        committed_h, w_h = propose_and_commit_weights(
            est, bank_hold, 9, confidence=0.9, action_mode="a_H_conservative_hold"
        )
        assert committed_h is False
        assert np.array_equal(w_h, init_w)

        est_a = estimate_noise_parameters(obs, action_mode="a_M_mixed_model")
        _, w_a = propose_and_commit_weights(est_a, bank_adapt, 9, confidence=0.9, action_mode="a_M_mixed_model")
        diffs.append(float(np.max(np.abs(w_a - prev_w))))
        prev_w = w_a

    assert bank_hold.epoch == 0
    assert all(np.isfinite(d) for d in diffs)
    assert max(diffs) < 2048.0
