"""V4.2 unit test: R2D2 recurrent encoder receives non-zero BPTT gradients & checkpoint roundtrips."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from avid.layer2.policy.replay_buffer import EpisodeRecord


def test_r2d2_encoder_updates_and_checkpoint_roundtrip(tmp_path: Path):
    agent = R2D2GraphAgent(hidden_dim=16, lr=0.05, target_update_interval=100, seed=99)
    Wz_before = agent.encoder.Wz.copy()
    Wq_before = agent.W_q.copy()

    ep = EpisodeRecord(
        episode_id="ep_grad",
        seed=5,
        observations=np.linspace(-0.5, 0.5, 4 * 30).reshape(4, 30),
        actions=np.array([0, 1, 4, 1], dtype=np.int64),
        rewards=np.array([0.2, 1.0, -0.5, 1.0], dtype=np.float64),
        dones=np.array([False, False, False, True], dtype=bool),
        init_hidden=np.zeros(16, dtype=np.float64),
    )
    agent.store_episode(ep)
    # Step 1 updates W_q (starting from 0); Step 2 backpropagates through W_q into GRU encoder!
    agent.train_on_sequences(batch_size=1, burn_in=1, learn_len=3, seed=1)
    m2 = agent.train_on_sequences(batch_size=1, burn_in=1, learn_len=3, seed=2)
    assert not np.allclose(agent.W_q, Wq_before)
    assert not np.allclose(agent.encoder.Wz, Wz_before)
    assert np.isfinite(m2["loss"]) and m2["train_steps"] == 2.0

    ckpt = tmp_path / "r2d2.json"
    sha = agent.save_checkpoint(ckpt)
    assert len(sha) == 64

    agent2 = R2D2GraphAgent(hidden_dim=16, seed=123)
    agent2.load_checkpoint(ckpt)
    assert np.array_equal(agent2.encoder.Wz, agent.encoder.Wz)
    assert np.array_equal(agent2.W_q, agent.W_q)
    assert agent2.train_steps == agent.train_steps
