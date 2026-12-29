"""Local Qiskit Aer Backend Adapter (Layer 1 — WP 2.1)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
import uuid

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from simulation.stimulus.hardware.backends.backend_interface import (
    ExecutionResult,
    QuantumExecutionBackend,
)


class AerExecutionBackend(QuantumExecutionBackend):
    def __init__(self, *, method: str = "stabilizer", backend_name: str = "qiskit_aer_local") -> None:
        self.method = method
        self.backend_name = backend_name

    @property
    def execution_class(self) -> str:
        return "hardware-informed simulation"

    def run_circuit(
        self,
        circuit: QuantumCircuit,
        *,
        shots: int,
        seed: int,
        circuit_hash: str,
        noise_model: Optional[Any] = None,
    ) -> ExecutionResult:
        sim = AerSimulator(noise_model=noise_model, method=self.method)
        job = sim.run(circuit, shots=shots, seed_simulator=seed)
        counts = {str(k): int(v) for k, v in job.result().get_counts().items()}
        return ExecutionResult(
            execution_class=self.execution_class,
            status="PASS",
            backend_name=self.backend_name,
            job_or_sim_id=f"aer-{uuid.uuid4().hex[:12]}",
            shots=int(shots),
            raw_counts=counts,
            captured_at_utc=datetime.now(timezone.utc).isoformat(),
            circuit_hash=circuit_hash,
            noise_or_hamiltonian_meta={
                "aer_method": self.method,
                "seed_simulator": int(seed),
                "has_noise_model": noise_model is not None,
            },
        )
