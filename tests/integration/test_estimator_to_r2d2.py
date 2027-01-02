"""T61 — Integration: estimator -> R2D2 policy (no truth leakage)."""

import numpy as np

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import align_episode_observations
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from simulation.reference.code_model.code_registry import load_code_profile


def test_estimator_to_r2d2_no_truth_leak() -> None:
    p = load_code_profile(3)
    syn = {"rounds": 2, "sX": np.zeros((2, 2, 4), np.uint8).tolist(), "sZ": np.zeros((2, 2, 4), np.uint8).tolist(), "dX": np.zeros((2, 2, 4), np.uint8).tolist(), "dZ": np.zeros((2, 2, 4), np.uint8).tolist()}
    aligned = align_episode_observations(syn, None, enable_control=False)
    est = estimate_noise_parameters(aligned[0])
    assert est.used_control_context is False
    g = build_graph_observation(p, syn, None, round_index=0)
    dec = R2D2GraphAgent(seed=2027).select_action(g, explore=False)
    assert dec.used_control_context is False
    assert np.isfinite(dec.confidence)
