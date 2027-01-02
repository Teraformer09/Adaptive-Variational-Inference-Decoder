"""T54 — Integration: validated code profile -> circuit supports, ancillas, dimensions & hashes."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit


def test_code_to_circuit_d3_and_d5_hashes_and_registers() -> None:
    for d, exp_q, exp_c in ((3, 17, 25), (5, 49, 73)):
        p = load_code_profile(d)
        b1 = build_surface_code_circuit(p, SurfaceCodeCircuitSpec(p.profile_id, d, 2, "Z", 0, "one_per_check"))
        b2 = build_surface_code_circuit(p, SurfaceCodeCircuitSpec(p.profile_id, d, 2, "Z", 0, "one_per_check"))
        assert b1.circuit.num_qubits == exp_q
        assert b1.circuit.num_clbits == exp_c
        assert b1.logical_circuit_hash == b2.logical_circuit_hash
        assert len(b1.register_layout.x_round_registers) == 2
        assert len(b1.register_layout.z_round_registers) == 2
