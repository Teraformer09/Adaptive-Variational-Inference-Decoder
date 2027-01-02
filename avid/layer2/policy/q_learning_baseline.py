"""
Tabular Q-Learning Baseline (AVID V4 — Layer 2C / WP 5).

Implements exact tabular Q-learning:
  Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]
for controlled paired comparison between syndrome-only state `s_t = S_t`
and control-informed state `s_t = (S_t, Z_t)`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

from avid.layer2.policy.adaptation_action_space import Q_BASELINE_ACTIONS


def discretize_observation(
    det_rate: float,
    control_overlap_feature: float | None = None,
) -> Tuple[int, ...]:
    syn_bin = int(np.digitize(det_rate, [0.05, 0.12, 0.22]))
    if control_overlap_feature is None:
        return (syn_bin,)
    ctrl_bin = int(np.digitize(control_overlap_feature, [0.15, 0.45]))
    return (syn_bin, ctrl_bin)


class TabularQLearningBaseline:
    def __init__(
        self,
        *,
        alpha: float = 0.25,
        gamma: float = 0.85,
        epsilon: float = 0.15,
        seed: int = 2026,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table: Dict[Tuple[int, ...], np.ndarray] = defaultdict(
            lambda: np.zeros(len(Q_BASELINE_ACTIONS), dtype=float)
        )

    def select_action(self, state: Tuple[int, ...], *, explore: bool = False) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, len(Q_BASELINE_ACTIONS)))
        return int(np.argmax(self.q_table[state]))

    def update(self, state: Tuple[int, ...], action: int, reward: float, next_state: Tuple[int, ...], done: bool = False) -> float:
        cur = float(self.q_table[state][action])
        target = reward if done else (reward + self.gamma * float(np.max(self.q_table[next_state])))
        td = target - cur
        self.q_table[state][action] = cur + self.alpha * td
        return float(td)
