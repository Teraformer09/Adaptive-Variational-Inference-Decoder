"""
Primary Control-Informed R2D2 Adaptive Policy (AVID V4 — Layer 2C / WP 6).

Integrates temporally ordered typed graph observations through a recurrent
encoder and learns bounded Q-values over the 5 estimation/adaptation strategies
using online TD(0) updates over a linear head (fast, deterministic, pure NumPy).
NEVER receives hidden ground-truth labels at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from avid.layer2.observation.graph_observation_builder import TypedGraphObservation
from avid.layer2.policy.adaptation_action_space import ACTIONS, N_ACTIONS
from avid.layer2.policy.recurrent_graph_encoder import RecurrentGraphEncoder, pool_typed_graph
from avid.layer2.policy.replay_buffer import ReplayTransition, SequenceReplayBuffer


@dataclass(frozen=True)
class PolicyDecision:
    action_id: int
    action_name: str
    q_values: np.ndarray
    confidence: float
    used_control_context: bool


class R2D2GraphAgent:
    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        lr: float = 0.08,
        gamma: float = 0.90,
        epsilon: float = 0.15,
        seed: int = 2026,
    ) -> None:
        self.encoder = RecurrentGraphEncoder(input_dim=30, hidden_dim=hidden_dim, seed=seed)
        self.W_q = np.zeros((N_ACTIONS, hidden_dim), dtype=float)
        self.b_q = np.zeros(N_ACTIONS, dtype=float)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.replay = SequenceReplayBuffer()
        self.h = self.encoder.init_hidden()

    def reset_episode(self) -> None:
        self.h = self.encoder.init_hidden()

    def q_values_from_hidden(self, h: np.ndarray) -> np.ndarray:
        return self.W_q @ h + self.b_q

    def select_action(
        self,
        obs: TypedGraphObservation,
        *,
        explore: bool = False,
    ) -> PolicyDecision:
        x = pool_typed_graph(obs)
        self.h = self.encoder.step(x, self.h)
        q = self.q_values_from_hidden(self.h)
        if explore and self.rng.random() < self.epsilon:
            aid = int(self.rng.integers(0, N_ACTIONS))
        else:
            aid = int(np.argmax(q))
        # Softmax confidence margin
        z = q - np.max(q)
        probs = np.exp(z) / np.sum(np.exp(z))
        return PolicyDecision(
            action_id=aid,
            action_name=ACTIONS[aid],
            q_values=q.copy(),
            confidence=float(probs[aid]),
            used_control_context=(obs.control_valid > 0.5),
        )

    def update(self, h_prev: np.ndarray, action_id: int, reward: float, h_next: np.ndarray, done: bool) -> float:
        q_cur = self.q_values_from_hidden(h_prev)[action_id]
        target = reward if done else (reward + self.gamma * float(np.max(self.q_values_from_hidden(h_next))))
        td_err = float(target - q_cur)
        self.W_q[action_id] += self.lr * td_err * h_prev
        self.b_q[action_id] += self.lr * td_err
        self.replay.add(ReplayTransition(obs_vec=h_prev.copy(), action_id=action_id, reward=reward, next_obs_vec=h_next.copy(), done=done))
        return td_err
