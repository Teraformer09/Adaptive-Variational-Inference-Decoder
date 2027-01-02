"""V4 Test — Dynamic circuit reconfiguration boundaries (E1)."""

import pytest

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import (
    DynamicCircuitConfig,
    DynamicCircuitManager,
)


def test_dynamic_circuit_reconfigures_safely_and_rejects_mid_round() -> None:
    mgr = DynamicCircuitManager()
    b3 = mgr.build(DynamicCircuitConfig("c1", "1.0", distance=3, rounds=2, schedule_mode="sequential_css"))
    assert b3.circuit.num_qubits == 17
    b3_hook = mgr.build(DynamicCircuitConfig("c2", "1.1", distance=3, rounds=2, schedule_mode="hook_mitigated_order"))
    assert b3_hook.logical_circuit_hash != b3.logical_circuit_hash
    b5 = mgr.build(DynamicCircuitConfig("c3", "2.0", distance=5, rounds=2, schedule_mode="interleaved_xz"))
    assert b5.circuit.num_qubits == 49
    assert mgr.history[-1]["revalidated_code_profile"] is True

    with pytest.raises(ValueError, match="Mid-round circuit mutation is forbidden"):
        mgr.build(DynamicCircuitConfig("bad", "2.1", distance=3, rounds=2), allow_mid_round=True)
