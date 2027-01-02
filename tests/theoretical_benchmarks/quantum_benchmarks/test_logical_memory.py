"""T70 — Theoretical benchmark: ideal logical memory vs uncorrectable weight-3 logical Z_L."""

from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.logical_observables import extract_round_records_from_counts
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit


def test_logical_memory_vs_logical_x_flip() -> None:
    p = load_code_profile(3)
    # Weight-3 logical X_L = (0, 3, 6) flips logical Z outcome with ZERO syndrome!
    faults = ((1, "X", 0), (1, "X", 3), (1, "X", 6))
    spec = SurfaceCodeCircuitSpec(p.profile_id, 3, 2, "Z", 0, "one_per_check", injected_faults=faults)
    built = build_surface_code_circuit(p, spec)
    cnt = AerSimulator(method="stabilizer").run(built.circuit, shots=32, seed_simulator=2027).result().get_counts()
    recs = extract_round_records_from_counts(cnt, p, rounds=2, logical_basis="Z")
    for r in recs:
        assert r["sZ_rounds"][1] == [0, 0, 0, 0]
        assert r["logical_outcome"] == 1
