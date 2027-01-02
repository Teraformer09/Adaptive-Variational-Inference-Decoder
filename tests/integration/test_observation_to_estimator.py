"""T60 — Integration: observation alignment -> graph build -> normalizer -> estimator."""

import numpy as np

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.normalisation.graph_normalizer import TypedGraphNormalizer
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import align_episode_observations
from simulation.reference.code_model.code_registry import load_code_profile


def test_observation_to_estimator_pipeline() -> None:
    p = load_code_profile(3)
    syn = {
        "rounds": 2,
        "sX": np.full((8, 2, 4), 0, dtype=np.uint8).tolist(),
        "sZ": np.full((8, 2, 4), 0, dtype=np.uint8).tolist(),
        "dX": np.full((8, 2, 4), 0, dtype=np.uint8).tolist(),
        "dZ": np.full((8, 2, 4), 0, dtype=np.uint8).tolist(),
    }
    ctrl = {0: {"n_ops": 32, "n_2q_ops": 16, "n_overlapping_ops": 8, "mean_duration_s": 5e-7, "mean_delivered_cmd_ratio": 1.0}}
    g = build_graph_observation(p, syn, ctrl[0], round_index=0)
    norm = TypedGraphNormalizer().fit([g])
    assert norm.transform(g).node_features.shape == (17, 6)

    aligned = align_episode_observations(syn, ctrl, enable_control=True)
    est0 = estimate_noise_parameters(aligned[0])
    est1 = estimate_noise_parameters(aligned[1])
    assert est0.used_control_context is True
    assert est1.used_control_context is False
