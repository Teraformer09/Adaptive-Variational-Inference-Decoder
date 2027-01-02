"""T47 — Unit tests for graph_observation_builder, graph_normalizer & feature_schema."""

import numpy as np
import pytest

from avid.layer2.normalisation.feature_schema import EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES
from avid.layer2.normalisation.graph_normalizer import TypedGraphNormalizer
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from simulation.reference.code_model.code_registry import load_code_profile


def test_graph_normalizer_schema_and_unfitted_error() -> None:
    assert len(NODE_FEATURE_NAMES) == 6
    assert len(EDGE_FEATURE_NAMES) == 4
    p3 = load_code_profile(3)
    syn = {
        "rounds": 1,
        "sX": np.zeros((2, 1, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((2, 1, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((2, 1, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((2, 1, 4), dtype=np.uint8).tolist(),
    }
    g = build_graph_observation(p3, syn, None, round_index=0)
    with pytest.raises(RuntimeError, match="must be fitted"):
        TypedGraphNormalizer().transform(g)

    norm = TypedGraphNormalizer().fit([g])
    gt = norm.transform(g)
    assert gt.node_features.shape == (17, 6)
    assert np.all(gt.node_features[:, -1] == 0.0)
