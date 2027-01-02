"""T14 — Valid schedule variants yield identical ideal stabilizer & logical behavior."""

from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import (
    DynamicCircuitConfig,
    DynamicCircuitManager,
)
from simulation.stimulus.hardware.circuits.logical_observables import extract_round_records_from_counts


def test_schedule_variants_agree_on_ideal_logical_action() -> None:
    p = load_code_profile(3)
    mgr = DynamicCircuitManager()
    for mode in ("sequential_css", "interleaved_xz", "hook_mitigated_order"):
        built = mgr.build(DynamicCircuitConfig(f"eq_{mode}", "1.0", distance=3, rounds=2, schedule_mode=mode))
        counts = AerSimulator(method="stabilizer").run(built.circuit, shots=32, seed_simulator=2027).result().get_counts()
        recs = extract_round_records_from_counts(counts, p, rounds=2, logical_basis="Z")
        for r in recs:
            assert r["logical_outcome"] == 0
            assert r["sZ_rounds"][0] == [0, 0, 0, 0]
            assert r["sZ_rounds"][1] == [0, 0, 0, 0]
            assert r["sX_rounds"][1] == r["sX_rounds"][0]
