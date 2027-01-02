"""Syndrome Stream Recorder (Output B — non-leaky observed syndromes only)."""

from __future__ import annotations

from typing import Dict, List

from simulation.stimulus.hardware.adapters.result_to_trajectory import SyndromeTrajectory


REQUIRED_SYNDROME_KEYS = frozenset({"trajectory_id", "rounds", "sX", "sZ", "dX", "dZ"})
FORBIDDEN_TRUTH_KEYS = frozenset(
    {"true_params", "true_regime", "logical_outcomes", "truth_sidecar", "error_pattern", "physical_faults"}
)


class SyndromeRecorder:
    def __init__(self) -> None:
        self._trajectories: List[Dict[str, object]] = []

    def record(self, trajectory: SyndromeTrajectory) -> None:
        payload = trajectory.to_inference_dict()
        if not isinstance(payload, dict):
            raise ValueError("Syndrome inference payload must be a dict")
        leaked = sorted(FORBIDDEN_TRUTH_KEYS.intersection(payload.keys()))
        if leaked:
            raise ValueError(f"Forbidden ground-truth field(s) in syndrome record: {leaked}")
        missing = sorted(REQUIRED_SYNDROME_KEYS.difference(payload.keys()))
        if missing:
            raise ValueError(f"Corrupted syndrome record missing required field(s): {missing}")
        self._trajectories.append(payload)

    @property
    def records(self) -> List[Dict[str, object]]:
        return list(self._trajectories)
