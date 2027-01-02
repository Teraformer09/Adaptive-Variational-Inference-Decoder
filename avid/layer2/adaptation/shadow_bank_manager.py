"""Atomic Active/Shadow Weight-Bank Manager (V4.2 structured + legacy Q7.8)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from avid.layer2.adaptation.adaptation_safety import validate_candidate_weights
from avid.layer2.adaptation.decoder_weight_mapper import StructuredDecoderWeights


class ShadowBankManager:
    def __init__(
        self,
        initial_weights_q7_8: np.ndarray,
        *,
        initial_structured: Optional[StructuredDecoderWeights] = None,
    ) -> None:
        self._active = np.asarray(initial_weights_q7_8, dtype=np.int32).copy()
        self._shadow = self._active.copy()
        self._active_structured: Optional[StructuredDecoderWeights] = initial_structured
        self._shadow_structured: Optional[StructuredDecoderWeights] = initial_structured
        self._history: List[Optional[StructuredDecoderWeights]] = [initial_structured]
        self._legacy_history: List[np.ndarray] = [self._active.copy()]
        self._epoch = 0
        self._commit_log: List[Dict[str, object]] = []

    @property
    def active_weights(self) -> np.ndarray:
        return self._active.copy()

    @property
    def active_structured(self) -> Optional[StructuredDecoderWeights]:
        return self._active_structured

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
                "timestamp_s": time.monotonic(),
            })
            return False
        self._shadow = np.asarray(candidate_q7_8, dtype=np.int32).copy()
        self._active, self._shadow = self._shadow, self._active
        self._epoch += 1
        self._legacy_history.append(self._active.copy())
        self._commit_log.append({
            "committed": True,
            "epoch": self._epoch,
            "reason": "atomic_shadow_swap",
            "confidence": float(confidence),
            "timestamp_s": time.monotonic(),
        })
        return True

    def stage_and_commit_structured(
        self,
        candidate: StructuredDecoderWeights,
        *,
        expected_profile_hash: str,
        confidence: float,
        min_confidence: float = 0.35,
        safe_boundary: bool = True,
    ) -> bool:
        """Atomically stage and commit a structured V4.2 X/Z + pair-factor weight bank."""
        if candidate.profile_hash != expected_profile_hash:
            self._commit_log.append({
                "committed": False,
                "epoch": self._epoch,
                "reason": "profile_hash_mismatch",
                "checksum": candidate.checksum,
                "timestamp_s": time.monotonic(),
            })
            return False
        if not np.all(np.isfinite(candidate.x_llr_float)) or not np.all(np.isfinite(candidate.z_llr_float)):
            self._commit_log.append({
                "committed": False,
                "epoch": self._epoch,
                "reason": "non_finite_candidate",
                "checksum": candidate.checksum,
                "timestamp_s": time.monotonic(),
            })
            return False
        ok_x, rx = validate_candidate_weights(candidate.x_llr_q7_8, confidence=confidence, min_confidence=min_confidence)
        ok_z, rz = validate_candidate_weights(candidate.z_llr_q7_8, confidence=confidence, min_confidence=min_confidence)
        if not ok_x or not ok_z or not safe_boundary:
            self._commit_log.append({
                "committed": False,
                "epoch": self._epoch,
                "reason": "unsafe_boundary" if not safe_boundary else (rx if not ok_x else rz),
                "checksum": candidate.checksum,
                "timestamp_s": time.monotonic(),
            })
            return False

        self._shadow_structured = candidate
        self._shadow = candidate.z_llr_q7_8.copy()
        # Atomic swap
        self._active_structured, self._shadow_structured = self._shadow_structured, self._active_structured
        self._active, self._shadow = self._shadow, self._active
        self._epoch += 1
        self._history.append(self._active_structured)
        self._legacy_history.append(self._active.copy())
        self._commit_log.append({
            "committed": True,
            "epoch": self._epoch,
            "reason": "atomic_structured_shadow_swap",
            "confidence": float(confidence),
            "checksum": candidate.checksum,
            "decoder_mode": candidate.decoder_mode,
            "timestamp_s": time.monotonic(),
        })
        return True

    def rollback_to_previous(self) -> bool:
        """Roll back active bank to the immediately preceding validated snapshot."""
        if len(self._legacy_history) <= 1:
            return False
        self._legacy_history.pop()
        self._active = self._legacy_history[-1].copy()
        if len(self._history) > 1:
            self._history.pop()
            self._active_structured = self._history[-1]
        self._commit_log.append({
            "committed": False,
            "epoch": self._epoch,
            "reason": "rolled_back_to_previous_bank",
            "timestamp_s": time.monotonic(),
        })
        return True
