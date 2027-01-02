"""Syndrome Stream Recorder (Output B — non-leaky observed syndromes only)."""

from __future__ import annotations

from typing import Dict, List

from simulation.stimulus.hardware.adapters.result_to_trajectory import SyndromeTrajectory


class SyndromeRecorder:
    def __init__(self) -> None:
        self._trajectories: List[Dict[str, object]] = []

    def record(self, trajectory: SyndromeTrajectory) -> None:
        self._trajectories.append(trajectory.to_inference_dict())

    @property
    def records(self) -> List[Dict[str, object]]:
        return list(self._trajectories)
