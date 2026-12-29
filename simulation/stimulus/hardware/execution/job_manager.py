"""Job Lifecycle Manager (Layer 1 — WP 2.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult


@dataclass
class JobRecord:
    job_id: str
    backend_name: str
    execution_class: str
    status: str
    circuit_hash: str


class JobManager:
    def __init__(self) -> None:
        self._records: List[JobRecord] = []

    def register(self, result: ExecutionResult) -> JobRecord:
        rec = JobRecord(
            job_id=result.job_or_sim_id,
            backend_name=result.backend_name,
            execution_class=result.execution_class,
            status=result.status,
            circuit_hash=result.circuit_hash,
        )
        self._records.append(rec)
        return rec

    @property
    def records(self) -> List[JobRecord]:
        return list(self._records)
