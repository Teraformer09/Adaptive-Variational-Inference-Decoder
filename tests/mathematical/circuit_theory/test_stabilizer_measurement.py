"""T13 — Ancilla-based X and Z stabilizer extraction agrees with projector algebra."""

import numpy as np
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.logical_observables import extract_round_records_from_counts
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit


def test_ancilla_extraction_matches_css_parity_d3() -> None:
    p = load_code_profile(3)
    spec = SurfaceCodeCircuitSpec(p.profile_id, 3, 2, "Z", 0, "one_per_check", injected_faults=((1, "Y", 4),))
    built = build_surface_code_circuit(p, spec)
    counts = AerSimulator(method="stabilizer").run(built.circuit, shots=64, seed_simulator=2027).result().get_counts()
    recs = extract_round_records_from_counts(counts, p, rounds=2, logical_basis="Z")
    for r in recs:
        dx = np.bitwise_xor(r["sX_rounds"][1], r["sX_rounds"][0])
        dz = np.bitwise_xor(r["sZ_rounds"][1], r["sZ_rounds"][0])
        assert dx.tolist() == p.code.Hx[:, 4].tolist()
        assert dz.tolist() == p.code.Hz[:, 4].tolist()
