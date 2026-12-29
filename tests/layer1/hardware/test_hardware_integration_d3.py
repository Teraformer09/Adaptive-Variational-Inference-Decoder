"""WP 2.1 / Gate G5 — d=3 Hardware Integration Tests (Aer, Runtime dry-run, Mocked live Runtime)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution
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

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_d3_aer_and_runtime_dry_run_keep_separate_execution_classes() -> None:
    profile = load_code_profile(3)
    cal = load_calibration_from_json(FIXTURE_D3)
    graph = build_coupling_graph(cal)
    layout = map_code_to_topology(profile, graph)
    assert layout.is_valid

    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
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

    jm = JobManager()
    col = ResultCollector()
    aer_res = run_aer_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        shots=128,
        seed=2026,
        noise_model=nm.noise_model,
        job_manager=jm,
        collector=col,
    )
    rt_res = run_runtime_execution(
        tqc.transpiled_circuit,
        circuit_hash=tqc.transpiled_circuit_hash,
        backend_name=cal.backend_name,
        shots=128,
        seed=2026,
        service=None,
        dry_run=True,
        job_manager=jm,
        collector=col,
    )

    assert aer_res.execution_class == "hardware-informed simulation"
    assert aer_res.status == "PASS"
    assert sum(aer_res.raw_counts.values()) == 128

    assert rt_res.execution_class == "hardware"
    assert rt_res.status == "INCONCLUSIVE"
    assert rt_res.raw_counts == {}
    assert rt_res.circuit_hash == aer_res.circuit_hash
    assert len(col.get_by_class("hardware")) == 1
    assert len(col.get_by_class("hardware-informed simulation")) == 1
    assert len(jm.records) == 2

    cm = build_circuit_manifest(built, tqc, layout)
    hm = build_hardware_manifest(cal)
    em = build_experiment_manifest(
        experiment_id="d3_step3_test",
        circuit_manifest=cm,
        hardware_manifest=hm,
        execution_results=[aer_res, rt_res],
    )
    assert em["circuit_manifest"]["transpilation"]["transpiled_circuit_hash"] == tqc.transpiled_circuit_hash
    assert em["hardware_manifest"]["snapshot_hash"] == cal.snapshot_hash


def test_runtime_rejects_local_aer_noise_model() -> None:
    from simulation.stimulus.hardware.backends.ibm_runtime_backend import IBMRuntimeExecutionBackend
    from qiskit import QuantumCircuit

    be = IBMRuntimeExecutionBackend(dry_run=True)
    with pytest.raises(ValueError, match="does not accept local Aer noise_model"):
        be.run_circuit(QuantumCircuit(1), shots=10, seed=1, circuit_hash="abc", noise_model=SimpleNamespace())


def test_aer_consecutive_seeds_are_statistically_independent() -> None:
    from simulation.stimulus.hardware.backends.aer_backend import AerExecutionBackend

    profile = load_code_profile(3)
    cal = load_calibration_from_json(FIXTURE_D3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id, distance=3, rounds=3,
        logical_basis="Z", initial_logical_bit=0, ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    nm = build_noise_model_from_calibration(cal, gate_scale=0.0, readout_scale=1.0)
    be = AerExecutionBackend()
    r1 = be.run_circuit(built.circuit, shots=256, seed=2026, circuit_hash=built.logical_circuit_hash, noise_model=nm.noise_model)
    r2 = be.run_circuit(built.circuit, shots=256, seed=2027, circuit_hash=built.logical_circuit_hash, noise_model=nm.noise_model)
    r1_rep = be.run_circuit(built.circuit, shots=256, seed=2026, circuit_hash=built.logical_circuit_hash, noise_model=nm.noise_model)
    assert r1.raw_counts == r1_rep.raw_counts
    overlap = len(set(r1.raw_counts) & set(r2.raw_counts))
    # Must NOT suffer Qiskit Aer 0.18.4's near-100% consecutive-seed overlap
    assert overlap < int(0.8 * min(len(r1.raw_counts), len(r2.raw_counts)))
