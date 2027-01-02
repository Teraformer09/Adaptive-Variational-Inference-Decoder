"""Syndrome Feature Extractor (AVID V4 — Layer 2A; non-leaky observed syndromes only)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def extract_syndrome_features(syndrome_dict: Dict[str, object], *, round_index: int) -> np.ndarray:
    """
    Extract compact per-round syndrome features from observed inference dict:
      [sx_mean, sz_mean, dx_mean, dz_mean, sx_max_check, sz_max_check].
    """
    sx = np.asarray(syndrome_dict["sX"], dtype=float)[:, round_index, :]
    sz = np.asarray(syndrome_dict["sZ"], dtype=float)[:, round_index, :]
    dx = np.asarray(syndrome_dict["dX"], dtype=float)[:, round_index, :]
    dz = np.asarray(syndrome_dict["dZ"], dtype=float)[:, round_index, :]
    return np.array(
        [
            float(sx.mean()),
            float(sz.mean()),
            float(dx.mean()),
            float(dz.mean()),
            float(sx.mean(axis=0).max()),
            float(sz.mean(axis=0).max()),
        ],
        dtype=float,
    )
