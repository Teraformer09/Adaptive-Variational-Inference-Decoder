"""Round Aligner & Duplicate/Missing Round Checker (Layer 1 — WP 3.1)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def align_rounds(
    round_ids: Sequence[int],
    *,
    expected_rounds: int,
) -> np.ndarray:
    """Verify strict monotonic 0..expected_rounds-1 alignment; reject missing/duplicate rounds."""
    arr = np.asarray(list(round_ids), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("round_ids must be 1D")
    if len(arr) != expected_rounds:
        raise ValueError(f"Missing/extra rounds: got {len(arr)}, expected {expected_rounds}")
    if len(set(arr.tolist())) != len(arr):
        raise ValueError(f"Duplicate round IDs detected: {arr.tolist()}")
    expected = np.arange(expected_rounds, dtype=np.int64)
    if not np.array_equal(arr, expected):
        raise ValueError(f"Misaligned round IDs: got {arr.tolist()}, expected {expected.tolist()}")
    return arr
