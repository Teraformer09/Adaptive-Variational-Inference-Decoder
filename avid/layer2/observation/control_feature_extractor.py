"""Control Feature Extractor (AVID V4 — Layer 2A)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def extract_control_features(ctrl_round: Optional[Dict[str, object]]) -> tuple[np.ndarray, float]:
    """
    Return (5-D control feature vector, valid_mask).
    Features: [n_ops/64, n_2q_ops/64, overlap_frac, mean_duration_us, deliv_cmd_ratio].
    Missing control degrades cleanly to zeros WITH valid_mask=0.0 (never silently valid!).
    """
    if ctrl_round is None:
        return np.zeros(5, dtype=float), 0.0
    n_ops = float(ctrl_round.get("n_ops", 0.0))
    n_2q = float(ctrl_round.get("n_2q_ops", 0.0))
    n_ov = float(ctrl_round.get("n_overlapping_ops", 0.0))
    dur_us = float(ctrl_round.get("mean_duration_s", 0.0)) * 1.0e6
    ratio = float(ctrl_round.get("mean_delivered_cmd_ratio", 1.0))
    ov_frac = n_ov / max(n_ops, 1.0)
    return np.array([n_ops / 64.0, n_2q / 64.0, ov_frac, dur_us, ratio], dtype=float), 1.0
