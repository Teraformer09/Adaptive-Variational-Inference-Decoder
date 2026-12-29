"""Detection Event Builder via Temporal XOR (Layer 1 — WP 3.1)."""

from __future__ import annotations

import numpy as np


def compute_detection_events(raw_syndromes: np.ndarray) -> np.ndarray:
    """
    Compute repeated-round detection events:
      d(0) = s(0),  d(t) = s(t) XOR s(t-1) for t >= 1
    consistent with `architecture/contracts/noise_channel_v1.yaml` (s(-1) = 0).
    """
    s = np.asarray(raw_syndromes, dtype=np.uint8)
    if s.ndim != 2:
        raise ValueError(f"Expected 2D array (rounds, n_checks), got shape {s.shape}")
    if not np.all((s == 0) | (s == 1)):
        raise ValueError("Syndrome array must contain binary {0, 1} entries")
    d = np.empty_like(s)
    d[0] = s[0]
    if s.shape[0] > 1:
        d[1:] = np.bitwise_xor(s[1:], s[:-1])
    return d
