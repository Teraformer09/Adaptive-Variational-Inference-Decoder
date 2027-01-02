"""V4.2 unit test: Prioritized contiguous sequence replay with burn-in & masks."""

from __future__ import annotations

import numpy as np

from avid.layer2.policy.replay_buffer import EpisodeRecord, PrioritizedSequenceReplayBuffer


def test_prioritized_sequence_replay_burn_in_and_priority_update():
    buf = PrioritizedSequenceReplayBuffer(capacity=16)
    for i in range(4):
        ep = EpisodeRecord(
            episode_id=f"ep_{i}",
            seed=100 + i,
            observations=np.full((4, 30), float(i), dtype=np.float64),
            actions=np.array([0, 1, 2, 3], dtype=np.int64),
            rewards=np.array([0.0, 0.5, 0.0, 1.0], dtype=np.float64),
            dones=np.array([False, False, False, True], dtype=bool),
            init_hidden=np.zeros(16, dtype=np.float64),
        )
        buf.add_episode(ep)
    assert len(buf) == 4
    seqs = buf.sample_sequences(2, burn_in=1, learn_len=3, seed=42)
    assert len(seqs) == 2
    for s in seqs:
        assert s.observations.shape == (4, 30)
        assert bool(s.burn_in_mask[0]) is True
        assert bool(np.all(s.learn_mask[1:4])) is True
        assert s.is_weight > 0.0
        buf.update_priority(s.buffer_index, 5.0)
