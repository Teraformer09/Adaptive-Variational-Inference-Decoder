"""WP 1.4–1.5 / Gates G2–G3 — Ideal d=5 Circuit Generation & ISA Transpilation Tests."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    build_surface_code_circuit,
)


def _run_ideal(qc, shots: int = 32, seed: int = 2026):
    sim = AerSimulator(method="stabilizer")
    return sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()


def test_d5_ideal_no_fault_rounds_and_logical_observable() -> None:
    profile = load_code_profile(5)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=5,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    assert built.circuit.num_qubits == 49  # 25 data + 12 X anc + 12 Z anc

    counts = _run_ideal(built.circuit, shots=32)
    records = extract_round_records_from_counts(counts, profile, rounds=2, logical_basis="Z")
    for rec in records:
        assert rec["sZ_rounds"][0] == [0] * 12
        assert rec["sZ_rounds"][1] == [0] * 12
        assert rec["sX_rounds"][1] == rec["sX_rounds"][0]
        assert rec["logical_outcome"] == 0
        assert rec["final_basis_stabilizers"] == [0] * 12


@pytest.mark.parametrize("pauli,data_idx", [("X", 12), ("Z", 12), ("Y", 0)])
def test_d5_injected_fault_matches_24_check_css_columns(pauli: str, data_idx: int) -> None:
    profile = load_code_profile(5)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=5,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        injected_faults=((1, pauli, data_idx),),
    )
    built = build_surface_code_circuit(profile, spec)
    counts = _run_ideal(built.circuit, shots=32)
    records = extract_round_records_from_counts(counts, profile, rounds=2, logical_basis="Z")

    expected_dx = profile.code.Hx[:, data_idx] if pauli in ("Z", "Y") else np.zeros(12, dtype=np.uint8)
    expected_dz = profile.code.Hz[:, data_idx] if pauli in ("X", "Y") else np.zeros(12, dtype=np.uint8)

    for rec in records:
        dx = np.bitwise_xor(rec["sX_rounds"][1], rec["sX_rounds"][0])
        dz = np.bitwise_xor(rec["sZ_rounds"][1], rec["sZ_rounds"][0])
        assert dx.tolist() == expected_dx.tolist()
        assert dz.tolist() == expected_dz.tolist()


def test_d5_reused_ancilla_37_qubits_and_isa_transpile() -> None:
    profile = load_code_profile(5)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=5,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=1,
        ancilla_strategy="reused_basis",
    )
    built = build_surface_code_circuit(profile, spec)
    assert built.circuit.num_qubits == 37  # 25 data + 12 shared ancillas
    tqc = transpile_to_isa(built, basis_gates=["cx", "id", "rz", "sx", "x"], seed_transpiler=2026)
    assert tqc.isa_report.is_valid
    assert len(tqc.final_layout) == 37
    recs = extract_round_records_from_counts(_run_ideal(built.circuit, shots=16), profile, rounds=2, logical_basis="Z")
    assert all(r["logical_outcome"] == 1 for r in recs)
