"""Circuit-to-Stimulus Adapter (Layer 1 — WP 3.2)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.adapters.result_to_trajectory import (
    SyndromeTrajectory,
    execution_result_to_trajectory,
)
from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution
from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    build_noise_model_from_calibration,
)
from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent
from simulation.stimulus.hardware.topology.coupling_graph import build_coupling_graph
from simulation.stimulus.hardware.topology.qubit_layout_mapper import map_code_to_topology


def generate_circuit_stimulus_trajectory(
    distance: int,
    calibration: HardwareCalibration,
    *,
    trajectory_id: str,
    rounds: int = 2,
    shots: int = 128,
    seed: int = 2026,
    logical_basis: str = "Z",
    initial_logical_bit: int = 0,
    ancilla_strategy: str = "one_per_check",
    correlated_events: List[CorrelatedPairEvent] | None = None,
    injected_faults: tuple[tuple[int, str, int], ...] = (),
    gate_scale: float = 1.0,
    readout_scale: float = 1.0,
) -> SyndromeTrajectory:
    profile = load_code_profile(distance)
    graph = build_coupling_graph(calibration)
    layout = map_code_to_topology(profile, graph, ancilla_strategy=ancilla_strategy)
    if not layout.is_valid:
        raise ValueError(f"Invalid topology layout for d={distance}: {layout.illegal_edges}")

    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=distance,
        rounds=rounds,
        logical_basis=logical_basis,
        initial_logical_bit=initial_logical_bit,
        ancilla_strategy=ancilla_strategy,
        injected_faults=injected_faults,
    )
    built = build_surface_code_circuit(profile, spec)
    tqc = transpile_to_isa(
        built,
        basis_gates=calibration.basis_gates,
        coupling_edges=graph.to_edge_pairs(),
        initial_layout=layout.logical_to_physical,
        optimization_level=0,
        seed_transpiler=seed,
    )
    nm = build_noise_model_from_calibration(
        calibration,
        gate_scale=gate_scale,
        readout_scale=readout_scale,
        correlated_events=correlated_events or (),
    )
    res = run_aer_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        shots=shots,
        seed=seed,
        noise_model=nm.noise_model,
    )
    fault_dicts = [{"round": r, "pauli": p, "data_qubit": q} for r, p, q in injected_faults]
    noise_meta: Dict[str, Any] = {
        "gate_scale": gate_scale,
        "readout_scale": readout_scale,
        "correlated_audit_count": len(nm.correlated_audit),
        "correlated_audit": nm.correlated_audit,
        "source_type": calibration.source_type,
        "unknown_fields": list(calibration.unknown_fields),
    }
    return execution_result_to_trajectory(
        res,
        profile,
        trajectory_id=trajectory_id,
        rounds=rounds,
        logical_basis=logical_basis,
        calibration_snapshot_hash=calibration.snapshot_hash,
        noise_metadata=noise_meta,
        injected_faults=fault_dicts,
    )
