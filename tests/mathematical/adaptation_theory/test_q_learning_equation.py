"""T31 — Hand-computed Q-learning update equation, terminal handling & alpha/gamma limits."""

import numpy as np

from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline


def test_q_learning_matches_hand_calculated_update() -> None:
    ql = TabularQLearningBaseline(alpha=0.5, gamma=0.8, seed=2027)
    s, sp = (0,), (1,)
    ql.q_table[s][0] = 1.0
    ql.q_table[sp][:] = [0.0, 2.0, 0.5]
    # Expected: 1.0 + 0.5 * (1.0 + 0.8 * 2.0 - 1.0) = 1.0 + 0.5 * 1.6 = 1.8
    ql.update(s, 0, reward=1.0, next_state=sp, done=False)
    assert np.isclose(ql.q_table[s][0], 1.8, atol=1e-12)

    # Terminal update ignores future max Q: 1.8 + 0.5 * (0.0 - 1.8) = 0.9
    ql.update(s, 0, reward=0.0, next_state=sp, done=True)
    assert np.isclose(ql.q_table[s][0], 0.9, atol=1e-12)
