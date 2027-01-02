"""Decoder Weight Mapper: probability -> signed Q7.8 LLR (AVID V4)."""

from __future__ import annotations

import numpy as np


def prob_to_q7_8_llr(p: float, *, clip_min: int = -32768, clip_max: int = 32767) -> int:
    pc = float(np.clip(p, 1.0e-5, 1.0 - 1.0e-5))
    llr = float(np.log((1.0 - pc) / pc))
    return int(np.clip(round(llr * 256.0), clip_min, clip_max))


def probs_to_q7_8_vector(probs: np.ndarray) -> np.ndarray:
    return np.array([prob_to_q7_8_llr(float(p)) for p in probs], dtype=np.int32)
