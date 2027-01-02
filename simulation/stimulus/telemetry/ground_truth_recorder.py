"""Isolated Hidden Ground-Truth Recorder (Evaluation-Only; FORBIDDEN in Layer 2)."""

from __future__ import annotations

from typing import Any, Dict, List


class GroundTruthRecorder:
    """Strictly isolated evaluation channel storing latent regimes, fault labels, and outcomes."""

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []

    def record(
        self,
        *,
        trajectory_id: str,
        true_regime: str,
        true_params: Dict[str, float],
        logical_outcomes: List[int],
    ) -> None:
        self._entries.append(
            {
                "trajectory_id": trajectory_id,
                "true_regime": true_regime,
                "true_params": dict(true_params),
                "logical_outcomes": list(logical_outcomes),
            }
        )

    def export_for_evaluation_only(self) -> List[Dict[str, Any]]:
        return list(self._entries)
