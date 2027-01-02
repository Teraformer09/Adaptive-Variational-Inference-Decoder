"""Deterministic SHA-256 Stream Seed Manager (AVID V4)."""

from __future__ import annotations

import hashlib


class ExperimentSeedManager:
    def __init__(self, master_seed: int = 2026) -> None:
        self.master_seed = int(master_seed)

    def derive(self, stream_name: str, index: int = 0) -> int:
        payload = f"avid-v4:{self.master_seed}:{stream_name}:{index}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF
