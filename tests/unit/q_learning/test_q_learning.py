"""T50 — Unit tests for q_learning_baseline discretization and update."""

from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline, discretize_observation


def test_q_learning_baseline_unit() -> None:
    assert discretize_observation(0.02, None) == (0,)
    assert discretize_observation(0.15, 0.3) == (2, 1)
    ql = TabularQLearningBaseline(alpha=0.5, gamma=0.8, seed=2027)
    ql.update((0, 0), 2, 1.0, (0, 0), done=True)
    assert ql.select_action((0, 0)) == 2
