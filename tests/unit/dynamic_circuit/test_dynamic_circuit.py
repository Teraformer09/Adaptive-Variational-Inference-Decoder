"""T42 — Unit tests for dynamic_circuit_manager snapshots, safe boundaries, and rollback."""

import pytest

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import (
    DynamicCircuitConfig,
    DynamicCircuitManager,
)


def test_dynamic_circuit_rollback_preserves_previous_snapshot() -> None:
    mgr = DynamicCircuitManager()
    ok_cfg = DynamicCircuitConfig("v1", "1.0", distance=3, rounds=2, schedule_mode="sequential_css")
    b1 = mgr.build(ok_cfg)
    assert mgr.active_config == ok_cfg
    assert len(mgr.history) == 1

    # Attempt invalid distance -> MUST raise and preserve previous snapshot untouched!
    bad_cfg = DynamicCircuitConfig("v_bad", "1.1", distance=7, rounds=2)
    with pytest.raises(ValueError, match="Unsupported distance"):
        mgr.build(bad_cfg)
    assert mgr.active_config == ok_cfg
    assert len(mgr.history) == 1

    # Attempt mid-round mutation -> MUST raise and preserve snapshot!
    with pytest.raises(ValueError, match="Mid-round"):
        mgr.build(DynamicCircuitConfig("v2", "1.2", distance=5, rounds=2), allow_mid_round=True)
    assert mgr.active_config == ok_cfg
    assert b1.circuit.num_qubits == 17
