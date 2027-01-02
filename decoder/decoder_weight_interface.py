"""Decoder Weight Interface converting Q7.8 LLRs to float LLRs."""

from __future__ import annotations

import numpy as np


def q7_8_to_float_llr(weights_q7_8: np.ndarray) -> np.ndarray:
    return np.asarray(weights_q7_8, dtype=float) / 256.0
