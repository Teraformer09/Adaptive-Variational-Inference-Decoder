"""Common Backend Interface & ExecutionResult Contract (Layer 1 — WP 2.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from qiskit import QuantumCircuit

VALID_EXECUTION_CLASSES = {
    "hardware",
    "hardware-informed simulation",
    "pulse simulation",
}


@dataclass(frozen=True)
class ExecutionResult:
    execution_class: str              # strictly one of VALID_EXECUTION_CLASSES
    status: str                       # "PASS" | "FAIL" | "INCONCLUSIVE"
    backend_name: str
    job_or_sim_id: str
    shots: int
    raw_counts: Dict[str, int]
    captured_at_utc: str
    circuit_hash: str
    noise_or_hamiltonian_meta: Dict[str, Any] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.execution_class not in VALID_EXECUTION_CLASSES:
            raise ValueError(
                f"Invalid execution_class '{self.execution_class}'; expected one of {sorted(VALID_EXECUTION_CLASSES)}"
            )
        if self.status not in ("PASS", "FAIL", "INCONCLUSIVE"):
            raise ValueError(f"Invalid status '{self.status}'")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "execution_class": self.execution_class,
            "status": self.status,
            "backend_name": self.backend_name,
            "job_or_sim_id": self.job_or_sim_id,
            "shots": self.shots,
            "raw_counts": self.raw_counts,
            "captured_at_utc": self.captured_at_utc,
            "circuit_hash": self.circuit_hash,
            "noise_or_hamiltonian_meta": self.noise_or_hamiltonian_meta,
            "errors": list(self.errors),
        }


class QuantumExecutionBackend(ABC):
    @property
    @abstractmethod
    def execution_class(self) -> str: ...

    @abstractmethod
    def run_circuit(
        self,
        circuit: QuantumCircuit,
        *,
        shots: int,
        seed: int,
        circuit_hash: str,
        noise_model: Optional[Any] = None,
    ) -> ExecutionResult: ...
