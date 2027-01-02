"""Monotonic Clock-Domain Timestamp Synchronizer (AVID V4 — WP 4)."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple


def synchronize_control_and_syndrome(
    control_by_round: Dict[int, Dict[str, object]],
    syndrome_rounds: List[int],
) -> Tuple[Dict[int, Dict[str, object] | None], Dict[str, int]]:
    """
    Align control summaries to syndrome round indices. Missing/out-of-order/late
    control entries map to `None` so Layer 2 safely falls back to syndrome-only.
    """
    aligned: Dict[int, Dict[str, object] | None] = {}
    stats = {"matched_rounds": 0, "missing_control_rounds": 0, "extra_control_rounds": 0}
    seen_s: Set[int] = set()
    for r in syndrome_rounds:
        ri = int(r)
        if ri in seen_s:
            raise ValueError(f"Duplicate syndrome round index {ri}")
        seen_s.add(ri)
        if ri in control_by_round:
            aligned[ri] = control_by_round[ri]
            stats["matched_rounds"] += 1
        else:
            aligned[ri] = None
            stats["missing_control_rounds"] += 1
    for r in control_by_round:
        if r >= 0 and r not in seen_s:
            stats["extra_control_rounds"] += 1
    return aligned, stats
