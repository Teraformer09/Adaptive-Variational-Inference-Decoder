"""V4 Test — R2D2 recurrent graph agent & fallback behavior."""

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from simulation.reference.code_model.code_registry import load_code_profile


def test_r2d2_recurrent_step_and_td_update() -> None:
    prof = load_code_profile(3)
    syn = {
        "rounds": 2,
        "sX": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
    }
    agent = R2D2GraphAgent(seed=2026)
    agent.reset_episode()
    h0 = agent.h.copy()
    g0 = build_graph_observation(prof, syn, None, round_index=0, enable_control=True)
    dec = agent.select_action(g0, explore=False)
    assert dec.used_control_context is False
    td = agent.update(h0, dec.action_id, 1.0, agent.h, done=False)
    assert np.isfinite(td)
    assert len(agent.replay) == 1
