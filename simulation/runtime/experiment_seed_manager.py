"""Deterministic SHA-256 Stream Seed Manager (AVID V4).

Derives named, statistically independent RNG streams from a single master seed
without touching NumPy's global random state. Supports paired common-random-number
(CRN) experiments by reusing identical stream names across comparison modes and
recording every derived seed for provenance auditing.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Tuple

import numpy as np


class ExperimentSeedManager:
    def __init__(self, master_seed: int = 2026) -> None:
        if isinstance(master_seed, bool) or not isinstance(master_seed, (int, np.integer)):
            raise TypeError(f"master_seed must be an integer, got {type(master_seed).__name__}")
        self.master_seed = int(master_seed)
        self._recorded: Dict[Tuple[str, int], int] = {}

    def derive(self, stream_name: str, index: int = 0) -> int:
        if not isinstance(stream_name, str) or not stream_name.strip():
            raise ValueError("stream_name must be a non-empty string")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or int(index) < 0:
            raise ValueError(f"index must be a non-negative integer, got {index!r}")
        idx = int(index)
        key = (stream_name, idx)
        payload = f"avid-v4:{self.master_seed}:{stream_name}:{idx}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF
        self._recorded[key] = seed
        return seed

    def rng(self, stream_name: str, index: int = 0) -> np.random.Generator:
        """Return a fresh independent numpy Generator for the named stream."""
        return np.random.default_rng(self.derive(stream_name, index))

    def recorded_seeds(self) -> Dict[str, int]:
        """Return a deterministic audit map of all derived stream seeds."""
        return {f"{name}:{idx}": seed for (name, idx), seed in sorted(self._recorded.items())}

    def fork_paired(self) -> "ExperimentSeedManager":
        """Create a fresh manager with the same master seed for paired CRN comparisons."""
        return ExperimentSeedManager(self.master_seed)
