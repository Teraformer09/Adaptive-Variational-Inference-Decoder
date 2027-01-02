"""
State & Ideal Stabilizer-Extraction Validator (AVID V4).

Verifies preparation normalization, deterministic check eigenvalues, round-0
projection semantics, and noiseless repeated-round consistency.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    build_surface_code_circuit,
)


def validate_logical_state_and_extraction(
    profile: CodeProfile,
    *,
    logical_basis: str = "Z",
    initial_logical_bit: int = 0,
    rounds: int = 3,
    shots: int = 64,
    seed: int = 2026,
) -> Dict[str, object]:
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=profile.distance,
        rounds=rounds,
        logical_basis=logical_basis,
        initial_logical_bit=initial_logical_bit,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    counts = AerSimulator(method="stabilizer").run(
        built.circuit, shots=shots, seed_simulator=seed
    ).result().get_counts()
    records = extract_round_records_from_counts(
        counts, profile, rounds=rounds, logical_basis=logical_basis
    )

    total_shots = sum(r["count"] for r in records)
    norm_ok = total_shots == shots
    det_basis_zero = True
    repeated_consistent = True
    logical_ok = True

    basis = logical_basis.upper()
    for r in records:
        if r["logical_outcome"] != initial_logical_bit:
            logical_ok = False
        if basis == "Z":
            if any(any(row) for row in r["sZ_rounds"]):
                det_basis_zero = False
            for t in range(1, rounds):
                if r["sX_rounds"][t] != r["sX_rounds"][0]:
                    repeated_consistent = False
        else:
            if any(any(row) for row in r["sX_rounds"]):
                det_basis_zero = False
            for t in range(1, rounds):
                if r["sZ_rounds"][t] != r["sZ_rounds"][0]:
                    repeated_consistent = False

    return {
        "profile_id": profile.profile_id,
        "logical_basis": basis,
        "initial_logical_bit": initial_logical_bit,
        "rounds": rounds,
        "shots": total_shots,
        "normalization_ok": norm_ok,
        "deterministic_basis_stabilizers_plus1": det_basis_zero,
        "repeated_rounds_consistent": repeated_consistent,
        "logical_eigenvalue_preserved": logical_ok,
        "all_passed": bool(norm_ok and det_basis_zero and repeated_consistent and logical_ok),
    }
