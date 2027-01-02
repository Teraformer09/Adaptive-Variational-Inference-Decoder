"""V4.2 system test (§19.1): Unmocked Layer 1 -> Layer 5 end-to-end execution (d=3 & d=5)."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_belief
from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.control_feature_extractor import extract_control_sequence
from avid.layer2.estimation.noise_belief import NoiseBelief
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_belief
from avid.layer2.estimation.syndrome_feature_extractor import extract_syndrome_features_v4_2
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from decoder.bp_decoder import decode_bp
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.simulation_orchestrator import simulate_v4_episode


def test_full_avid_layer1_to_layer5_d3_and_d5_unmocked():
    for d, cal, shots in (
        (3, "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json", 32),
        (5, "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json", 16),
    ):
        prof = load_code_profile(d)
        reg = PairEdgeRegistry.from_code_profile(prof)

        # Noiseless control case
        ep0 = simulate_v4_episode(
            episode_id=f"e2e_noiseless_d{d}", distance=d, calibration_json=cal,
            master_seed=1900 + d, rounds=2, shots=shots, gate_scale=0.0, readout_scale=0.0, zz_mean_hz=0.0,
        )
        assert ep0.double_counting_verified is True

        # Stochastic correlated run through EVERY layer
        ep = simulate_v4_episode(
            episode_id=f"e2e_stoch_d{d}", distance=d, calibration_json=cal,
            master_seed=1910 + d, rounds=3, shots=shots, regime_label="R_P",
            gate_scale=0.8, readout_scale=1.0, zz_mean_hz=1.8e5, active_k_edges=3, timesteps=12,
        )
        assert "true_params" not in ep.syndrome_inference_dict
        sf = extract_syndrome_features_v4_2(ep.syndrome_inference_dict)
        cf = extract_control_sequence(ep.control_summary_by_round, 3)[-1]
        belief, diag = estimate_noise_belief(prof, reg, syndrome_features=sf, control_features=cf, mode="joint", n_shots=shots)
        assert belief.profile_hash == prof.profile_hash
        assert diag["streams_used"] == ["syndrome", "control"]

        agent = R2D2GraphAgent(seed=1920)
        agent.reset_episode()
        g = build_graph_observation(prof, ep.syndrome_inference_dict, ep.control_summary_by_round.get(2), round_index=2)
        dec = agent.select_action(g, explore=False)
        assert 0 <= dec.action_id < 5

        b_init = NoiseBelief(
            distance=d, profile_hash=prof.profile_hash,
            p_x_single=np.full(prof.n_data, 0.01), p_z_single=np.full(prof.n_data, 0.01),
            p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
            p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.9, validity={},
        )
        w_init = belief_to_decoder_weights(b_init, reg, decoder_mode="correlated_bp")
        bank = ShadowBankManager(w_init.z_llr_q7_8, initial_structured=w_init)
        committed, w_act, reason = propose_and_commit_belief(belief, reg, bank, decoder_mode="correlated_bp", min_confidence=0.1)
        assert committed is True or reason in ("below_min_meaningful_delta", "conservative_hold")

        dx = np.asarray(ep.syndrome_inference_dict["dX"], dtype=np.uint8)[:, -1, :]
        dz = np.asarray(ep.syndrome_inference_dict["dZ"], dtype=np.uint8)[:, -1, :]
        rx = decode_bp(prof.code.Hx, dx[0], w_act, channel="Z", decoder_mode="correlated_bp", registry=reg, max_iter=8)
        rz = decode_bp(prof.code.Hz, dz[0], w_act, channel="X", decoder_mode="correlated_bp", registry=reg, max_iter=8)
        assert rx["numerical_ok"] is True and rz["numerical_ok"] is True
        assert rx["estimate"].shape == (prof.n_data,)
        assert rz["estimate"].shape == (prof.n_data,)
