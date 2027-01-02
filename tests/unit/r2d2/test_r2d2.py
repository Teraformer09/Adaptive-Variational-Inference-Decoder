"""T49 — Unit tests for r2d2_agent, recurrent_graph_encoder, replay_buffer & action_space."""

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.adaptation_action_space import ACTIONS
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from avid.layer2.policy.recurrent_graph_encoder import RecurrentGraphEncoder, pool_typed_graph
from avid.layer2.policy.replay_buffer import ReplayTransition, SequenceReplayBuffer
from simulation.reference.code_model.code_registry import load_code_profile


def test_r2d2_components_and_replay_buffer() -> None:
    p = load_code_profile(3)
    syn = {"rounds": 1, "sX": np.zeros((1, 1, 4), np.uint8).tolist(), "sZ": np.zeros((1, 1, 4), np.uint8).tolist(), "dX": np.zeros((1, 1, 4), np.uint8).tolist(), "dZ": np.zeros((1, 1, 4), np.uint8).tolist()}
    g = build_graph_observation(p, syn, None, round_index=0)
    vec = pool_typed_graph(g)
    assert vec.shape == (30,)
    enc = RecurrentGraphEncoder(30, 16, seed=2027)
    assert enc.step(vec, enc.init_hidden()).shape == (16,)

    rb = SequenceReplayBuffer(capacity=2)
    for i in range(3):
        rb.add(ReplayTransition(vec, i % 5, 1.0, vec, False))
    assert len(rb) == 2
    assert len(rb.sample(2, seed=2027)) == 2

    agent = R2D2GraphAgent(seed=2027)
    dec = agent.select_action(g, explore=False)
    assert dec.action_name in ACTIONS
