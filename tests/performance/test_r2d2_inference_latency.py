"""Phase 10 performance test (T106): R2D2 graph-recurrent inference latency."""

from __future__ import annotations

import time

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from simulation.reference.code_model.code_registry import load_code_profile


def test_r2d2_inference_latency_recorded():
    prof = load_code_profile(3)
    syn = {
        "rounds": 2,
        "sX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
    }
    g = build_graph_observation(prof, syn, None, round_index=0, enable_control=False)
    agent = R2D2GraphAgent(seed=10601)
    agent.reset_episode()
    t0 = time.perf_counter()
    dec = agent.select_action(g, explore=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"T106 r2d2_infer_ms={elapsed_ms:.3f} action={dec.action_id}")
    assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0
    assert 0 <= dec.action_id < 5
