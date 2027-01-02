"""Sequence & Prioritized Episode Replay Buffer for Faithful R2D2 (AVID V4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class ReplayTransition:
    obs_vec: np.ndarray
    action_id: int
    reward: float
    next_obs_vec: np.ndarray
    done: bool


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    seed: int
    observations: np.ndarray   # shape (T, obs_dim)
    actions: np.ndarray        # shape (T,), int
    rewards: np.ndarray        # shape (T,), float
    dones: np.ndarray          # shape (T,), bool
    init_hidden: np.ndarray    # shape (hidden_dim,)

    def __post_init__(self) -> None:
        T = int(self.observations.shape[0])
        if T < 1:
            raise ValueError("EpisodeRecord must have length >= 1")
        if self.actions.shape != (T,) or self.rewards.shape != (T,) or self.dones.shape != (T,):
            raise ValueError("EpisodeRecord sequences must share exact length T")
        if not np.all(np.isfinite(self.observations)) or not np.all(np.isfinite(self.rewards)):
            raise ValueError("EpisodeRecord contains non-finite observations or rewards")


@dataclass(frozen=True)
class SampledSequence:
    buffer_index: int
    episode_id: str
    observations: np.ndarray   # shape (burn_in + learn_len, obs_dim)
    actions: np.ndarray        # shape (burn_in + learn_len,)
    rewards: np.ndarray        # shape (burn_in + learn_len,)
    dones: np.ndarray          # shape (burn_in + learn_len,)
    burn_in_mask: np.ndarray   # shape (burn_in + learn_len,), bool
    learn_mask: np.ndarray     # shape (burn_in + learn_len,), bool
    init_hidden: np.ndarray
    is_weight: float


class SequenceReplayBuffer:
    """Legacy single-transition buffer retained for backwards compatibility."""

    def __init__(self, capacity: int = 2048) -> None:
        self.capacity = int(capacity)
        self._items: List[ReplayTransition] = []

    def add(self, tr: ReplayTransition) -> None:
        if len(self._items) >= self.capacity:
            self._items.pop(0)
        self._items.append(tr)

    def sample(self, batch_size: int, seed: int = 0) -> List[ReplayTransition]:
        if not self._items:
            return []
        rng = np.random.default_rng(seed)
        k = min(int(batch_size), len(self._items))
        idxs = rng.choice(len(self._items), size=k, replace=False)
        return [self._items[int(i)] for i in idxs]

    def __len__(self) -> int:
        return len(self._items)


class PrioritizedSequenceReplayBuffer:
    """Contiguous episode replay buffer with burn-in, padding masks & PER priorities."""

    def __init__(
        self,
        *,
        capacity: int = 256,
        alpha: float = 0.6,
        eps: float = 1.0e-3,
    ) -> None:
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self._episodes: List[EpisodeRecord] = []
        self._priorities: List[float] = []

    def add_episode(self, ep: EpisodeRecord, *, priority: float | None = None) -> None:
        if len(self._episodes) >= self.capacity:
            self._episodes.pop(0)
            self._priorities.pop(0)
        p = float(priority) if priority is not None else (max(self._priorities) if self._priorities else 1.0)
        if not np.isfinite(p) or p <= 0.0:
            raise ValueError(f"Priority must be finite and > 0, got {p!r}")
        self._episodes.append(ep)
        self._priorities.append(p)

    def update_priority(self, buffer_index: int, abs_td_error: float) -> None:
        if 0 <= buffer_index < len(self._priorities):
            self._priorities[buffer_index] = float(max(abs(abs_td_error), 0.0) + self.eps)

    def sample_sequences(
        self,
        batch_size: int,
        *,
        burn_in: int = 1,
        learn_len: int = 2,
        beta: float = 0.4,
        seed: int = 0,
    ) -> List[SampledSequence]:
        if not self._episodes:
            return []
        rng = np.random.default_rng(seed)
        prios = np.asarray(self._priorities, dtype=np.float64) ** self.alpha
        probs = prios / np.sum(prios)
        k = min(int(batch_size), len(self._episodes))
        chosen = rng.choice(len(self._episodes), size=k, replace=False, p=probs)
        total_len = int(burn_in) + int(learn_len)

        raw_weights = (len(self._episodes) * probs[chosen]) ** (-float(beta))
        norm_weights = raw_weights / max(float(raw_weights.max()), 1e-12)

        out: List[SampledSequence] = []
        for rank, ep_idx in enumerate(chosen):
            ep = self._episodes[int(ep_idx)]
            T = ep.observations.shape[0]
            obs_dim = ep.observations.shape[1]
            obs_pad = np.zeros((total_len, obs_dim), dtype=np.float64)
            act_pad = np.zeros(total_len, dtype=np.int64)
            rew_pad = np.zeros(total_len, dtype=np.float64)
            done_pad = np.ones(total_len, dtype=bool)
            b_mask = np.zeros(total_len, dtype=bool)
            l_mask = np.zeros(total_len, dtype=bool)

            copy_n = min(T, total_len)
            obs_pad[:copy_n] = ep.observations[:copy_n]
            act_pad[:copy_n] = ep.actions[:copy_n]
            rew_pad[:copy_n] = ep.rewards[:copy_n]
            done_pad[:copy_n] = ep.dones[:copy_n]
            actual_burn = min(int(burn_in), max(0, copy_n - 1))
            b_mask[:actual_burn] = True
            l_mask[actual_burn:copy_n] = True

            out.append(
                SampledSequence(
                    buffer_index=int(ep_idx),
                    episode_id=ep.episode_id,
                    observations=obs_pad,
                    actions=act_pad,
                    rewards=rew_pad,
                    dones=done_pad,
                    burn_in_mask=b_mask,
                    learn_mask=l_mask,
                    init_hidden=ep.init_hidden.copy(),
                    is_weight=float(norm_weights[rank]),
                )
            )
        return out

    def __len__(self) -> int:
        return len(self._episodes)
