"""Adaptation Safety Guards (bounds, confidence gate, hysteresis; AVID V4)."""

from __future__ import annotations

import numpy as np


def validate_candidate_weights(
    weights_q7_8: np.ndarray,
    *,
    confidence: float,
    min_confidence: float = 0.35,
    min_val: int = -32768,
    max_val: int = 32767,
) -> tuple[bool, str]:
    arr = np.asarray(weights_q7_8)
    if arr.ndim != 1 or arr.size == 0:
        return False, "empty_or_non_1d_weights"
    if not np.all(np.isfinite(arr)):
        return False, "non_finite_weights"
    if int(np.min(arr)) < min_val or int(np.max(arr)) > max_val:
        return False, "q7_8_bounds_violation"
    if confidence < min_confidence:
        return False, "below_confidence_gate"
    return True, "ok"
