"""Readout Error & Assignment Matrix Extractor (Layer 1 — WP 1.2)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def extract_readout_matrix(
    raw_qubit: Dict[str, Any],
) -> Tuple[Optional[Tuple[Tuple[float, float], Tuple[float, float]]], Optional[float]]:
    """
    Build row-stochastic 2x2 readout assignment matrix [[P(0|0), P(1|0)], [P(0|1), P(1|1)]].
    Returns (None, None) when unavailable instead of fabricating values.
    """
    mat = raw_qubit.get("readout_assignment_matrix")
    if mat is not None:
        r0 = (float(mat[0][0]), float(mat[0][1]))
        r1 = (float(mat[1][0]), float(mat[1][1]))
        p_err = 0.5 * (r0[1] + r1[0])
        return (r0, r1), p_err

    p01 = raw_qubit.get("prob_meas1_prep0")
    p10 = raw_qubit.get("prob_meas0_prep1")
    if p01 is not None and p10 is not None:
        a, b = float(p01), float(p10)
        return ((1.0 - a, a), (b, 1.0 - b)), 0.5 * (a + b)

    re = raw_qubit.get("readout_error")
    if re is not None:
        p = float(re)
        return ((1.0 - p, p), (p, 1.0 - p)), p

    return None, None
