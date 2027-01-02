"""T83 — Theoretical benchmark: tabular Q-learning converges to exact finite-MDP optimal policy."""

from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline


def test_bellman_optimality_matches_exact_value_iteration() -> None:
    # 3-state chain s0 -> (a=1) s1 -> (a=1) terminal r=+2; other actions give r=0
    ql = TabularQLearningBaseline(alpha=0.5, gamma=0.9, seed=2027)
    for _ in range(60):
        ql.update((0,), 0, 0.0, (0,), done=False)
        ql.update((0,), 1, 0.0, (1,), done=False)
        ql.update((0,), 2, 0.1, (1,), done=False)
        ql.update((1,), 0, 0.0, (1,), done=False)
        ql.update((1,), 1, 2.0, (2,), done=True)
        ql.update((1,), 2, 0.0, (2,), done=True)
    # Exact optimal: Q*(1,1)=2.0, Q*(0,1)=0.9*2.0=1.8, Q*(0,2)=0.1+0.9*2.0=1.9
    assert ql.select_action((1,)) == 1
    assert ql.select_action((0,)) == 2
