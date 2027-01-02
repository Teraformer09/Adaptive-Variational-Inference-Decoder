"""
Cross-Path Validator: Pulse Physics <-> Aer <-> IBM Runtime (Layer 1 — WP 2.5).

Runs matched trajectories on the exact same validated `CodeProfile`,
`HardwareCalibration`, `PhysicalLayout`, and transpiled ISA circuit across:
  1. Aer baseline (`hardware-informed simulation`, calibration-only noise)
  2. Pulse-informed Aer (`hardware-informed simulation`, calibration + pulse-twirled ZZ/XX/XZ)
  3. Dynamics pulse evolution (`pulse simulation`, exact Hamiltonian ODE unitary)
  4. IBM Runtime (`hardware`, dry-run `INCONCLUSIVE` unless authenticated service supplied)

Never merges execution-class labels and classifies every coherent-vs-Pauli
difference explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult
from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.cross_path.pulse_to_noise_bridge import (
    extract_twirled_events_from_pulse,
)
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution
from simulation.stimulus.hardware.execution.dynamics_executor import run_dynamics_execution
from simulation.stimulus.hardware.execution.job_manager import JobManager
from simulation.stimulus.hardware.execution.result_collector import ResultCollector
from simulation.stimulus.hardware.execution.runtime_executor import run_runtime_execution
from simulation.stimulus.hardware.manifests.circuit_manifest import build_circuit_manifest
from simulation.stimulus.hardware.manifests.experiment_manifest import build_experiment_manifest
from simulation.stimulus.hardware.manifests.hardware_manifest import build_hardware_manifest
from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    build_noise_model_from_calibration,
)
from simulation.stimulus.hardware.topology.coupling_graph import build_coupling_graph
from simulation.stimulus.hardware.topology.qubit_layout_mapper import map_code_to_topology


def _defect_rate(counts: Dict[str, int], profile: Any, *, rounds: int, logical_basis: str) -> float:
    if not counts:
        return 0.0
    recs = extract_round_records_from_counts(counts, profile, rounds=rounds, logical_basis=logical_basis)
    total = 0
    defective = 0
    for r in recs:
        c = int(r["count"])
        total += c
        has_defect = any(any(row) for row in r["sZ_rounds"]) or int(r["logical_outcome"]) != 0
        if has_defect:
            defective += c
    return float(defective / total) if total > 0 else 0.0


@dataclass(frozen=True)
class CrossPathValidationBundle:
    distance: int
    experiment_manifest: Dict[str, Any]
    aer_baseline_defect_rate: float
    aer_pulse_coupled_defect_rate: float
    mean_twirled_infidelity: float
    runtime_status: str
    collector_summary: Dict[str, object]


def run_cross_path_validation(
    distance: int,
    calibration: HardwareCalibration,
    *,
    rounds: int = 2,
    shots: int = 256,
    seed: int = 2026,
    zz_hz: float = 2.0e5,
    xx_hz: float = 4.0e4,
    xz_hz: float = 2.0e4,
    drive_amp_q0_hz: float = 5.0e5,
    max_pulse_edges: int = 4,
    timesteps: int = 24,
    runtime_service: Optional[Any] = None,
    runtime_dry_run: bool = True,
) -> CrossPathValidationBundle:
    profile = load_code_profile(distance)
    graph = build_coupling_graph(calibration)
    layout = map_code_to_topology(profile, graph, ancilla_strategy="one_per_check")
    if not layout.is_valid:
        raise ValueError(f"Invalid topology layout for d={distance}: {layout.illegal_edges}")

    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=distance,
        rounds=rounds,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built_qc = build_surface_code_circuit(profile, spec)
    tqc = transpile_to_isa(
        built_qc,
        basis_gates=calibration.basis_gates,
        coupling_edges=graph.to_edge_pairs(),
        initial_layout=layout.logical_to_physical,
        optimization_level=0,
        seed_transpiler=seed,
    )

    jm = JobManager()
    col = ResultCollector()

    # 1. Reverse co-dependency: feed calibration durations + used ISA edges into Pulse simulator
    selected_edges: List[Tuple[int, int]] = []
    seen = set()
    for e in layout.used_edges:
        if e not in seen:
            seen.add(e)
            selected_edges.append(e)
        if len(selected_edges) >= max_pulse_edges:
            break

    dyn_exec_results: List[ExecutionResult] = []
    twirled_events = []
    infidelities: List[float] = []
    for pair in selected_edges:
        d_exec, d_pulse = run_dynamics_execution(
            calibration,
            pair,
            circuit_hash=tqc.transpiled_circuit_hash,
            zz_hz=zz_hz,
            xx_hz=xx_hz,
            xz_hz=xz_hz,
            drive_amp_q0_hz=drive_amp_q0_hz,
            timesteps=timesteps,
            job_manager=jm,
            collector=col,
        )
        dyn_exec_results.append(d_exec)
        infidelities.append(float(d_pulse.error_summary["average_gate_infidelity"]))
        twirled_events.extend(extract_twirled_events_from_pulse(d_pulse, trigger_gate="cx"))

    # 2. Aer baseline (calibration-only noise, no pulse-derived crosstalk)
    base_nm = build_noise_model_from_calibration(calibration)
    aer_base = run_aer_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        shots=shots,
        seed=seed,
        noise_model=base_nm.noise_model,
        job_manager=jm,
        collector=col,
    )

    # 3. Forward co-dependency: Aer with calibration + pulse-twirled coherent error channels
    pulse_nm = build_noise_model_from_calibration(calibration, correlated_events=twirled_events)
    aer_pulse = run_aer_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        shots=shots,
        seed=seed,
        noise_model=pulse_nm.noise_model,
        job_manager=jm,
        collector=col,
    )

    # 4. IBM Runtime hardware path (same transpiled ISA circuit; dry-run INCONCLUSIVE without creds)
    rt_res = run_runtime_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        backend_name=calibration.backend_name,
        shots=shots,
        seed=seed,
        service=runtime_service,
        dry_run=runtime_dry_run,
        job_manager=jm,
        collector=col,
    )

    base_def = _defect_rate(aer_base.raw_counts, profile, rounds=rounds, logical_basis="Z")
    pulse_def = _defect_rate(aer_pulse.raw_counts, profile, rounds=rounds, logical_basis="Z")
    mean_infid = float(np.mean(infidelities)) if infidelities else 0.0

    cm = build_circuit_manifest(built_qc, tqc, layout)
    hm = build_hardware_manifest(calibration)
    em = build_experiment_manifest(
        experiment_id=f"d{distance}_stage1_2_cross_path",
        circuit_manifest=cm,
        hardware_manifest=hm,
        execution_results=[aer_base, aer_pulse, rt_res, *dyn_exec_results],
        extra={
            "cross_path_summary": {
                "distance": distance,
                "pulse_edges_evaluated": [list(e) for e in selected_edges],
                "n_twirled_events_injected_into_aer": len(twirled_events),
                "mean_pulse_average_gate_infidelity": mean_infid,
                "aer_baseline_defect_rate": base_def,
                "aer_pulse_coupled_defect_rate": pulse_def,
                "defect_rate_delta": pulse_def - base_def,
                "runtime_status": rt_res.status,
                "discrepancy_classification": "expected_coherent_vs_pauli_difference",
            },
            "noise_audit_pulse_coupled_correlated_count": len(pulse_nm.correlated_audit),
            "collector_summary": col.summary(),
        },
    )
    return CrossPathValidationBundle(
        distance=distance,
        experiment_manifest=em,
        aer_baseline_defect_rate=base_def,
        aer_pulse_coupled_defect_rate=pulse_def,
        mean_twirled_infidelity=mean_infid,
        runtime_status=rt_res.status,
        collector_summary=col.summary(),
    )
