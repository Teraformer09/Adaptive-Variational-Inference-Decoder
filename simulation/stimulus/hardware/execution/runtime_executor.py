"""IBM Runtime Executor (Layer 1 — WP 2.1; no silent fallback to Aer)."""

from __future__ import annotations

from typing import Any, Optional

from qiskit import QuantumCircuit

from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult
from simulation.stimulus.hardware.backends.ibm_runtime_backend import IBMRuntimeExecutionBackend
from simulation.stimulus.hardware.execution.job_manager import JobManager
from simulation.stimulus.hardware.execution.result_collector import ResultCollector


def run_runtime_execution(
    circuit: QuantumCircuit,
    *,
    circuit_hash: str,
    backend_name: str = "ibm_sherbrooke",
    shots: int = 512,
    seed: int = 2026,
    service: Optional[Any] = None,
    dry_run: bool = True,
    job_manager: Optional[JobManager] = None,
    collector: Optional[ResultCollector] = None,
) -> ExecutionResult:
    backend = IBMRuntimeExecutionBackend(backend_name=backend_name, service=service, dry_run=dry_run)
    res = backend.run_circuit(circuit, shots=shots, seed=seed, circuit_hash=circuit_hash)
    if job_manager is not None:
        job_manager.register(res)
    if collector is not None:
        collector.add(res)
    return res
