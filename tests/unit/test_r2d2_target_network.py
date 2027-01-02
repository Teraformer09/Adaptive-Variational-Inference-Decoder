"""V4.2 unit test: R2D2 target network isolation & periodic synchronization."""

from __future__ import annotations

import numpy as np

from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from avid.layer2.policy.replay_buffer import EpisodeRecord


def test_r2d2_target_network_isolated_until_sync():
    agent = R2D2GraphAgent(hidden_dim=16, lr=0.1, target_update_interval=50, seed=2026)
    init_tgt_Wz = agent.target_encoder.Wz.copy()
    init_tgt_Wq = agent.target_W_q.copy()

    ep = EpisodeRecord(
        episode_id="t_iso",
        seed=1,
        observations=np.ones((3, 30), dtype=np.float64) * 0.3,
        actions=np.array([1, 1, 1], dtype=np.int64),
        rewards=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        dones=np.array([False, False, True], dtype=bool),
        init_hidden=np.zeros(16, dtype=np.float64),
    )
    agent.store_episode(ep)
    agent.train_on_sequences(batch_size=1, burn_in=1, learn_len=2, seed=7)

    # Online updated, target STRICTLY unchanged!
    assert not np.array_equal(agent.W_q, init_tgt_Wq)
    assert np.array_equal(agent.target_encoder.Wz, init_tgt_Wz)
    assert np.array_equal(agent.target_W_q, init_tgt_Wq)

    # Explicit sync propagates parameters cleanly
    agent.sync_target_network(tau=1.0)
    assert np.array_equal(agent.target_encoder.Wz, agent.encoder.Wz)
    assert np.array_equal(agent.target_W_q, agent.W_q)
