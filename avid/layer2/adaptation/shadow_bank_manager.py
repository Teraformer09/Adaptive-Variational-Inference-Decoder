"""Atomic Active/Shadow Weight-Bank Manager (preserves FPGA fast-path contract)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from avid.layer2.adaptation.adaptation_safety import validate_candidate_weights


class ShadowBankManager:
    def __init__(self, initial_weights_q7_8: np.ndarray) -> None:
        self._active = np.asarray(initial_weights_q7_8, dtype=np.int32).copy()
        self._shadow = self._active.copy()
        self._epoch = 0
        self._commit_log: List[Dict[str, object]] = []

    @property
    def active_weights(self) -> np.ndarray:
        return self._active.copy()

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def commit_log(self) -> List[Dict[str, object]]:
        return list(self._commit_log)

    def stage_and_commit(
        self,
        candidate_q7_8: np.ndarray,
        *,
        confidence: float,
        min_confidence: float = 0.35,
        safe_boundary: bool = True,
    ) -> bool:
        ok, reason = validate_candidate_weights(
            candidate_q7_8, confidence=confidence, min_confidence=min_confidence
        )
        if not ok or not safe_boundary:
            self._commit_log.append({
                "committed": False,
                "epoch": self._epoch,
                "reason": reason if not ok else "unsafe_boundary",
            })
            return False
        # Stage in shadow bank first, then swap atomically
        self._shadow = np.asarray(candidate_q7_8, dtype=np.int32).copy()
        self._active, self._shadow = self._shadow, self._active
        self._epoch += 1
        self._commit_log.append({
            "committed": True,
            "epoch": self._epoch,
            "reason": "atomic_shadow_swap",
            "confidence": float(confidence),
        })
        return True
