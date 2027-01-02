"""T33 — R2D2 recurrent state initialization, reset & no cross-episode leakage."""

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from simulation.reference.code_model.code_registry import load_code_profile


def test_r2d2_recurrent_reset_eliminates_cross_episode_leak() -> None:
    p = load_code_profile(3)
    syn_hi = {
        "rounds": 1,
        "sX": np.ones((2, 1, 4), dtype=np.uint8).tolist(),
        "sZ": np.ones((2, 1, 4), dtype=np.uint8).tolist(),
        "dX": np.ones((2, 1, 4), dtype=np.uint8).tolist(),
        "dZ": np.ones((2, 1, 4), dtype=np.uint8).tolist(),
    }
    syn_lo = {k: (1 if k == "rounds" else np.zeros((2, 1, 4), dtype=np.uint8).tolist()) for k in syn_hi}

    agent = R2D2GraphAgent(seed=2027)
    agent.reset_episode()
    g_lo = build_graph_observation(p, syn_lo, None, round_index=0)
    d_clean = agent.select_action(g_lo, explore=False)
    h_clean = agent.h.copy()

    # Pollute hidden state with high-noise episode, then reset
    g_hi = build_graph_observation(p, syn_hi, None, round_index=0)
    agent.select_action(g_hi, explore=False)
    assert not np.allclose(agent.h, h_clean)

    agent.reset_episode()
    d_after = agent.select_action(g_lo, explore=False)
    assert np.allclose(agent.h, h_clean, atol=1e-12)
    assert d_after.action_id == d_clean.action_id
