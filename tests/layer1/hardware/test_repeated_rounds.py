"""WP 1.4 / Gate G2 — Repeated-Round Consistency & Ancilla Reuse Tests (d=3)."""

from __future__ import annotations

import numpy as np
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    build_surface_code_circuit,
)


def test_d3_reused_ancilla_strategy_reduces_qubits_and_preserves_syndromes() -> None:
    profile = load_code_profile(3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=3,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="reused_basis",
        injected_faults=((1, "X", 4), (2, "Z", 1)),
    )
    built = build_surface_code_circuit(profile, spec)
    assert built.circuit.num_qubits == 13  # 9 data + 4 shared ancillas

    sim = AerSimulator(method="stabilizer")
    counts = sim.run(built.circuit, shots=128, seed_simulator=2026).result().get_counts()
    records = extract_round_records_from_counts(counts, profile, rounds=3, logical_basis="Z")

    for rec in records:
        assert rec["sZ_rounds"][0] == [0, 0, 0, 0]
        assert np.bitwise_xor(rec["sZ_rounds"][1], rec["sZ_rounds"][0]).tolist() == profile.code.Hz[:, 4].tolist()
        assert np.bitwise_xor(rec["sX_rounds"][2], rec["sX_rounds"][1]).tolist() == profile.code.Hx[:, 1].tolist()
