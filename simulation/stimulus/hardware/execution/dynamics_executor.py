"""Dynamics Executor wrapping pulse experiments in ExecutionResult contract (Layer 1 — WP 2.5)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple
import uuid

from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult
from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.execution.job_manager import JobManager
from simulation.stimulus.hardware.execution.result_collector import ResultCollector
from simulation.stimulus.hardware.pulse_physics.pulse_experiment_runner import (
    PulsePairExperimentResult,
    run_pulse_pair_experiment,
)


def run_dynamics_execution(
    calibration: HardwareCalibration,
    pair: Tuple[int, int],
    *,
    circuit_hash: str,
    zz_hz: float = 1.5e5,
    xx_hz: float = 0.0,
    xz_hz: float = 0.0,
    drive_amp_q0_hz: float = 0.0,
    drive_amp_q1_hz: float = 0.0,
    pulse_shape: str = "gaussian",
    timesteps: int = 40,
    job_manager: Optional[JobManager] = None,
    collector: Optional[ResultCollector] = None,
) -> tuple[ExecutionResult, PulsePairExperimentResult]:
    pulse_res = run_pulse_pair_experiment(
        calibration,
        pair,
        drive_amp_q0_hz=drive_amp_q0_hz,
        drive_amp_q1_hz=drive_amp_q1_hz,
        zz_hz=zz_hz,
        xx_hz=xx_hz,
        xz_hz=xz_hz,
        pulse_shape=pulse_shape,
        timesteps=timesteps,
    )
    exec_res = ExecutionResult(
        execution_class="pulse simulation",
        status="PASS",
        backend_name=f"scipy_midpoint_expm({calibration.backend_name})",
        job_or_sim_id=f"dyn-{uuid.uuid4().hex[:12]}",
        shots=0,
        raw_counts={},
        captured_at_utc=datetime.now(timezone.utc).isoformat(),
        circuit_hash=circuit_hash,
        noise_or_hamiltonian_meta=pulse_res.to_dict(),
    )
    if job_manager is not None:
        job_manager.register(exec_res)
    if collector is not None:
        collector.add(exec_res)
    return exec_res, pulse_res
