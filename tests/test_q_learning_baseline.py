"""V4 Test — Tabular Q-learning baseline paired update."""

from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline, discretize_observation


def test_q_learning_update_increases_rewarded_action() -> None:
    ql = TabularQLearningBaseline(alpha=0.5, gamma=0.8, seed=2026)
    s_ctrl = discretize_observation(0.08, 0.5)
    for _ in range(10):
        ql.update(s_ctrl, 1, 1.0, s_ctrl, done=True)
    assert ql.select_action(s_ctrl, explore=False) == 1
