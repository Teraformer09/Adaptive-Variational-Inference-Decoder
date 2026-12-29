"""WP 1.3 & 2.1 / Gates G3 & G5 — d=5 Topology Mapping & Hardware Integration Tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution
from simulation.stimulus.hardware.execution.runtime_executor import run_runtime_execution
from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    build_noise_model_from_calibration,
)
from simulation.stimulus.hardware.topology.coupling_graph import build_coupling_graph
from simulation.stimulus.hardware.topology.qubit_layout_mapper import map_code_to_topology

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d5_fails_explicitly_on_17_qubit_d3_backend() -> None:
    profile_d5 = load_code_profile(5)
    cal_d3 = load_calibration_from_json(FIXTURE_D3)
    with pytest.raises(ValueError, match="fewer than required 49"):
        map_code_to_topology(profile_d5, build_coupling_graph(cal_d3), ancilla_strategy="one_per_check")


def test_d5_49q_topology_aer_and_runtime_dry_run() -> None:
    profile = load_code_profile(5)
    cal = load_calibration_from_json(FIXTURE_D5)
    graph = build_coupling_graph(cal)
    layout = map_code_to_topology(profile, graph, ancilla_strategy="one_per_check")
    assert layout.is_valid
    assert len(layout.data_map) == 25
    assert len(layout.x_ancilla_map) == 12
    assert len(layout.z_ancilla_map) == 12

    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=5,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    tqc = transpile_to_isa(
        built,
        basis_gates=cal.basis_gates,
        coupling_edges=graph.to_edge_pairs(),
        initial_layout=layout.logical_to_physical,
        optimization_level=0,
        seed_transpiler=2026,
    )
    nm = build_noise_model_from_calibration(cal)
    aer_res = run_aer_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        shots=64,
        seed=2026,
        noise_model=nm.noise_model,
    )
    rt_res = run_runtime_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        backend_name=cal.backend_name,
        shots=64,
        seed=2026,
        dry_run=True,
    )
    assert aer_res.status == "PASS" and aer_res.execution_class == "hardware-informed simulation"
    assert rt_res.status == "INCONCLUSIVE" and rt_res.execution_class == "hardware"
    assert aer_res.circuit_hash == rt_res.circuit_hash
