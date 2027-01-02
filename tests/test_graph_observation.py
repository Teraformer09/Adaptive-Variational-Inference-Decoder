"""V4 Test — Typed graph observation & train-only node/edge-type normalization."""

import numpy as np

from avid.layer2.normalisation.graph_normalizer import TypedGraphNormalizer
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from simulation.reference.code_model.code_registry import load_code_profile


def test_typed_graph_preserves_ids_types_and_missing_mask() -> None:
    prof = load_code_profile(3)
    syn = {
        "rounds": 2,
        "sX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
    }
    ctrl = {"n_ops": 40, "n_2q_ops": 24, "n_overlapping_ops": 10, "mean_duration_s": 4e-7, "mean_delivered_cmd_ratio": 1.02}
    g_ctrl = build_graph_observation(prof, syn, ctrl, round_index=0, enable_control=True)
    g_miss = build_graph_observation(prof, syn, None, round_index=0, enable_control=True)
    assert g_ctrl.node_features.shape == (17, 6)
    assert g_ctrl.control_valid == 1.0
    assert g_miss.control_valid == 0.0

    norm = TypedGraphNormalizer().fit([g_ctrl, g_miss])
    t_miss = norm.transform(g_miss)
    # Validity mask column must remain strictly preserved after normalization
    assert np.all(t_miss.node_features[:, -1] == 0.0)
    assert np.all(t_miss.edge_features[:, -1] == 0.0)
