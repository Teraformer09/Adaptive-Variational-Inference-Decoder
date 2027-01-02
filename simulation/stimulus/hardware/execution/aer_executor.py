"""Aer Executor (Layer 1 — WP 2.1)."""

from __future__ import annotations

from typing import Any, Optional

from qiskit import QuantumCircuit

from simulation.stimulus.hardware.backends.aer_backend import AerExecutionBackend
from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult
from simulation.stimulus.hardware.execution.job_manager import JobManager
from simulation.stimulus.hardware.execution.result_collector import ResultCollector


def run_aer_execution(
    circuit: QuantumCircuit,
    *,
    circuit_hash: str,
    shots: int = 512,
    seed: int = 2026,
    noise_model: Optional[Any] = None,
    method: str = "stabilizer",
    job_manager: Optional[JobManager] = None,
    collector: Optional[ResultCollector] = None,
) -> ExecutionResult:
    backend = AerExecutionBackend(method=method)
    res = backend.run_circuit(
        circuit, shots=shots, seed=seed, circuit_hash=circuit_hash, noise_model=noise_model
    )
    if job_manager is not None:
        job_manager.register(res)
    if collector is not None:
        collector.add(res)
    return res
