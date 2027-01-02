"""T62 — Integration: R2D2 action -> bounded adaptation & conservative fallback."""

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import AlignedRoundObservation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from simulation.reference.code_model.code_registry import load_code_profile


def test_r2d2_action_flows_to_bounded_adaptation() -> None:
    p = load_code_profile(3)
    syn = {"rounds": 1, "sX": np.zeros((2, 1, 4), np.uint8).tolist(), "sZ": np.zeros((2, 1, 4), np.uint8).tolist(), "dX": np.zeros((2, 1, 4), np.uint8).tolist(), "dZ": np.zeros((2, 1, 4), np.uint8).tolist()}
    g = build_graph_observation(p, syn, None, round_index=0)
    dec = R2D2GraphAgent(seed=2027).select_action(g, explore=False)
    est = estimate_noise_parameters(AlignedRoundObservation(0, np.array([0.05] * 6), np.zeros(5), 0.0, "syndrome_only_fallback"), action_mode=dec.action_name)
    sb = ShadowBankManager(probs_to_q7_8_vector(np.full(9, 0.01)))
    propose_and_commit_weights(est, sb, 9, confidence=dec.confidence, action_mode=dec.action_name)
    assert np.all(np.isfinite(sb.active_weights))
