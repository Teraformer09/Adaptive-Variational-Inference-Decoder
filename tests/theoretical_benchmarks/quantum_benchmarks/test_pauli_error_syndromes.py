"""T69 — Theoretical benchmark: Hx eZ and Hz eX match injected circuit Pauli outcomes."""

import numpy as np
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.logical_observables import extract_round_records_from_counts
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit


def test_pauli_error_syndromes_match_matrix_product() -> None:
    p = load_code_profile(3)
    for q in range(9):
        spec = SurfaceCodeCircuitSpec(p.profile_id, 3, 2, "Z", 0, "one_per_check", injected_faults=((1, "Z", q),))
        built = build_surface_code_circuit(p, spec)
        cnt = AerSimulator(method="stabilizer").run(built.circuit, shots=16, seed_simulator=2027 + q).result().get_counts()
        rec = extract_round_records_from_counts(cnt, p, rounds=2, logical_basis="Z")[0]
        dx = np.bitwise_xor(rec["sX_rounds"][1], rec["sX_rounds"][0])
        assert dx.tolist() == p.code.Hx[:, q].tolist()
