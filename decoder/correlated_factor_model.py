"""Joint Binary Pair-Factor Probability Model (AVID V4.2).

Represents normalized joint distributions over (e_u, e_v) in {00, 01, 10, 11},
preserving correlation rather than collapsing into independent marginals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class PairFactorModel:
    """Normalized joint distribution over binary error indicators (e_u, e_v)."""

    pair: Tuple[int, int]
    mechanism: str
    probs: np.ndarray  # shape (4,) corresponding to (00, 01, 10, 11)

    def __post_init__(self) -> None:
        arr = np.asarray(self.probs, dtype=np.float64).copy()
        if arr.shape != (4,):
            raise ValueError(f"PairFactorModel probs must have shape (4,), got {arr.shape}")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"PairFactorModel probs must be finite and non-negative, got {arr!r}")
        total = float(np.sum(arr))
        if not np.isclose(total, 1.0, atol=1e-9):
            raise ValueError(f"PairFactorModel probs must sum to 1.0, got {total}")
        if total <= 0.0:
            raise ValueError("PairFactorModel probs sum to zero")
        arr /= total
        arr.setflags(write=False)
        object.__setattr__(self, "probs", arr)

    @classmethod
    def independent(cls, pair: Tuple[int, int], p_u: float, p_v: float, *, mechanism: str = "IND") -> "PairFactorModel":
        pu = float(np.clip(p_u, 0.0, 0.5))
        pv = float(np.clip(p_v, 0.0, 0.5))
        return cls(
            pair=pair,
            mechanism=mechanism,
            probs=np.array([(1.0 - pu) * (1.0 - pv), (1.0 - pu) * pv, pu * (1.0 - pv), pu * pv], dtype=np.float64),
        )

    @classmethod
    def correlated_pair_event(
        cls,
        pair: Tuple[int, int],
        p_pair_11: float,
        *,
        mechanism: str = "ZZ",
    ) -> "PairFactorModel":
        """Pure correlated pair fault: emits (1,1) with probability p_pair_11 and (0,0) otherwise."""
        pp = float(p_pair_11)
        if not np.isfinite(pp) or pp < 0.0 or pp > 0.5:
            raise ValueError(f"p_pair_11 must lie in [0.0, 0.5], got {p_pair_11!r}")
        return cls(
            pair=pair,
            mechanism=mechanism,
            probs=np.array([1.0 - pp, 0.0, 0.0, pp], dtype=np.float64),
        )

    @classmethod
    def composed_without_double_counting(
        cls,
        pair: Tuple[int, int],
        p_single_u: float,
        p_single_v: float,
        p_pair_11: float,
        *,
        mechanism: str = "ZZ",
    ) -> "PairFactorModel":
        """Independent single-qubit faults XORed with an explicit correlated (1,1) pair fault."""
        pu = float(np.clip(p_single_u, 0.0, 0.5))
        pv = float(np.clip(p_single_v, 0.0, 0.5))
        pp = float(np.clip(p_pair_11, 0.0, 0.5))
        ind = np.array([(1.0 - pu) * (1.0 - pv), (1.0 - pu) * pv, pu * (1.0 - pv), pu * pv], dtype=np.float64)
        # XOR with (1,1) swaps 00<->11 and 01<->10.
        swapped = ind[[3, 2, 1, 0]]
        joint = (1.0 - pp) * ind + pp * swapped
        return cls(pair=pair, mechanism=mechanism, probs=joint)

    def marginals(self) -> Tuple[float, float]:
        p_u = float(self.probs[2] + self.probs[3])
        p_v = float(self.probs[1] + self.probs[3])
        return p_u, p_v

    def log_probs(self, eps: float = 1.0e-12) -> np.ndarray:
        return np.log(np.maximum(self.probs, eps))
