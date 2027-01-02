"""
IBM Qiskit Runtime Backend Adapter (Layer 1 — WP 2.1).

Strictly circuit-level ISA execution via Qiskit Runtime (SDK 2.x).
NO `qiskit.pulse` import (removed in Qiskit 2.0).
When IBM credentials are unavailable, returns an explicit `INCONCLUSIVE` result
and NEVER silently substitutes Aer for QPU hardware evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from qiskit import QuantumCircuit

from simulation.stimulus.hardware.backends.backend_interface import (
    ExecutionResult,
    QuantumExecutionBackend,
)


class IBMRuntimeExecutionBackend(QuantumExecutionBackend):
    def __init__(
        self,
        backend_name: str = "ibm_sherbrooke",
        *,
        service: Optional[Any] = None,
        dry_run: bool = True,
    ) -> None:
        self.backend_name = backend_name
        self._service = service
        self.dry_run = dry_run

    @property
    def execution_class(self) -> str:
        return "hardware"

    def run_circuit(
        self,
        circuit: QuantumCircuit,
        *,
        shots: int,
        seed: int,
        circuit_hash: str,
        noise_model: Optional[Any] = None,
    ) -> ExecutionResult:
        if noise_model is not None:
            raise ValueError("IBM Runtime hardware backend does not accept local Aer noise_model")
        captured = datetime.now(timezone.utc).isoformat()
        if self.dry_run or self._service is None:
            reason = (
                "dry_run_requested_no_qpu_job_submitted"
                if self.dry_run
                else "ibm_runtime_credentials_unavailable"
            )
            return ExecutionResult(
                execution_class=self.execution_class,
                status="INCONCLUSIVE",
                backend_name=self.backend_name,
                job_or_sim_id="none_dry_run",
                shots=int(shots),
                raw_counts={},
                captured_at_utc=captured,
                circuit_hash=circuit_hash,
                noise_or_hamiltonian_meta={"dry_run": self.dry_run, "seed_note": int(seed), "auto_fallback_to_aer": False},
                errors=(reason,),
            )

        # Live Runtime submission path (requires injected authenticated service)
        from qiskit_ibm_runtime import SamplerV2

        backend = self._service.backend(self.backend_name)
        sampler = SamplerV2(mode=backend)
        job = sampler.run([circuit], shots=shots)
        result = job.result()
        pub = result[0]
        counts: dict[str, int] = {}
        if hasattr(pub.data, "meas"):
            counts = {str(k): int(v) for k, v in pub.data.meas.get_counts().items()}
        return ExecutionResult(
            execution_class=self.execution_class,
            status="PASS",
            backend_name=self.backend_name,
            job_or_sim_id=str(job.job_id()),
            shots=int(shots),
            raw_counts=counts,
            captured_at_utc=captured,
            circuit_hash=circuit_hash,
            noise_or_hamiltonian_meta={"runtime_sampler_v2": True, "auto_fallback_to_aer": False},
        )
