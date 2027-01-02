"""Result Collector with Strict Execution-Class Separation (Layer 1 — WP 2.1)."""

from __future__ import annotations

from typing import Dict, List

from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult


class ResultCollector:
    def __init__(self) -> None:
        self._by_class: Dict[str, List[ExecutionResult]] = {
            "hardware": [],
            "hardware-informed simulation": [],
            "pulse simulation": [],
        }

    def add(self, result: ExecutionResult) -> None:
        self._by_class[result.execution_class].append(result)

    def get_by_class(self, execution_class: str) -> List[ExecutionResult]:
        if execution_class not in self._by_class:
            raise KeyError(f"Unknown execution_class '{execution_class}'")
        return list(self._by_class[execution_class])

    def summary(self) -> Dict[str, object]:
        return {
            cls: [
                {
                    "backend": r.backend_name,
                    "job_or_sim_id": r.job_or_sim_id,
                    "status": r.status,
                    "shots": r.shots,
                    "circuit_hash": r.circuit_hash,
                }
                for r in items
            ]
            for cls, items in self._by_class.items()
        }
