"""T32 — Bellman consistency on an exact 2-state MDP solved independently."""

import numpy as np

from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline


def test_bellman_consistency_two_state_mdp() -> None:
    # Action 0 gives r=0 staying at s=0; action 1 gives r=1 going to terminal s=1
    gamma = 0.9
    ql = TabularQLearningBaseline(alpha=0.5, gamma=gamma, seed=2027)
    s0, s1 = (0,), (1,)
    for _ in range(40):
        ql.update(s0, 0, 0.0, s0, done=False)
        ql.update(s0, 1, 1.0, s1, done=True)
        ql.update(s0, 2, 0.2, s1, done=True)
    assert np.isclose(ql.q_table[s0][1], 1.0, atol=1e-6)
    assert np.isclose(ql.q_table[s0][2], 0.2, atol=1e-6)
    # Optimal Q*(s0, 0) = 0 + 0.9 * max_a Q*(s0, a) = 0.9
    assert np.isclose(ql.q_table[s0][0], 0.9, atol=0.05)
    assert ql.select_action(s0) == 1
