"""WP 1.4–1.5 / Gates G2–G3 — Ideal d=3 Circuit Generation & ISA Transpilation Tests."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.isa_validator import validate_isa_circuit
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    build_surface_code_circuit,
)


def _run_ideal(qc, shots: int = 128, seed: int = 2026):
    sim = AerSimulator(method="stabilizer")
    return sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()


def test_d3_ideal_no_fault_rounds_and_logical_observable_z_basis() -> None:
    profile = load_code_profile(3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=3,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    assert built.circuit.num_qubits == 17  # 9 data + 4 X anc + 4 Z anc
    assert built.register_layout.ancilla_strategy == "one_per_check"

    counts = _run_ideal(built.circuit, shots=128)
    records = extract_round_records_from_counts(counts, profile, rounds=3, logical_basis="Z")
    for rec in records:
        # Z-stabilizers are +1 eigenstates from round 0 onward on |0>^9
        for r in range(3):
            assert rec["sZ_rounds"][r] == [0, 0, 0, 0]
        # Rounds 1 and 2 repeat round 0's projected X-stabilizer eigenvalue deterministically
        assert rec["sX_rounds"][1] == rec["sX_rounds"][0]
        assert rec["sX_rounds"][2] == rec["sX_rounds"][0]
        assert rec["logical_outcome"] == 0
        assert rec["final_basis_stabilizers"] == [0, 0, 0, 0]


@pytest.mark.parametrize("pauli", ["X", "Z", "Y"])
@pytest.mark.parametrize("data_idx", [0, 4, 8])
def test_d3_injected_single_qubit_fault_matches_css_columns(pauli: str, data_idx: int) -> None:
    profile = load_code_profile(3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        injected_faults=((1, pauli, data_idx),),
    )
    built = build_surface_code_circuit(profile, spec)
    counts = _run_ideal(built.circuit, shots=64)
    records = extract_round_records_from_counts(counts, profile, rounds=2, logical_basis="Z")

    expected_dx = profile.code.Hx[:, data_idx] if pauli in ("Z", "Y") else np.zeros(4, dtype=np.uint8)
    expected_dz = profile.code.Hz[:, data_idx] if pauli in ("X", "Y") else np.zeros(4, dtype=np.uint8)

    for rec in records:
        dx = np.bitwise_xor(rec["sX_rounds"][1], rec["sX_rounds"][0])
        dz = np.bitwise_xor(rec["sZ_rounds"][1], rec["sZ_rounds"][0])
        assert dx.tolist() == expected_dx.tolist()
        assert dz.tolist() == expected_dz.tolist()


def test_d3_logical_one_preparation_and_x_basis() -> None:
    profile = load_code_profile(3)
    spec_z1 = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=1,
        ancilla_strategy="one_per_check",
    )
    built_z1 = build_surface_code_circuit(profile, spec_z1)
    recs_z1 = extract_round_records_from_counts(_run_ideal(built_z1.circuit, shots=64), profile, rounds=2, logical_basis="Z")
    assert all(r["logical_outcome"] == 1 for r in recs_z1)
    assert all(r["sZ_rounds"][0] == [0, 0, 0, 0] for r in recs_z1)

    spec_x0 = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=2,
        logical_basis="X",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built_x0 = build_surface_code_circuit(profile, spec_x0)
    recs_x0 = extract_round_records_from_counts(_run_ideal(built_x0.circuit, shots=64), profile, rounds=2, logical_basis="X")
    assert all(r["logical_outcome"] == 0 for r in recs_x0)
    assert all(r["sX_rounds"][0] == [0, 0, 0, 0] for r in recs_x0)


def test_d3_isa_transpilation_and_hash_reproducibility() -> None:
    profile = load_code_profile(3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built_a = build_surface_code_circuit(profile, spec)
    built_b = build_surface_code_circuit(profile, spec)
    assert built_a.logical_circuit_hash == built_b.logical_circuit_hash

    basis = ["cx", "id", "rz", "sx", "x"]
    t_a = transpile_to_isa(built_a, basis_gates=basis, seed_transpiler=2026)
    t_b = transpile_to_isa(built_b, basis_gates=basis, seed_transpiler=2026)
    assert t_a.isa_report.is_valid
    assert t_a.transpiled_circuit_hash == t_b.transpiled_circuit_hash
    assert len(t_a.final_layout) == 17

    bad = validate_isa_circuit(built_a.circuit, basis_gates=["rz", "sx", "x"])
    assert not bad.is_valid
    assert "cx" in bad.unsupported_instructions
