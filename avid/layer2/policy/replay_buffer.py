"""Sequence Replay Buffer for R2D2 (AVID V4 — Layer 2C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class ReplayTransition:
    obs_vec: np.ndarray
    action_id: int
    reward: float
    next_obs_vec: np.ndarray
    done: bool


class SequenceReplayBuffer:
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
