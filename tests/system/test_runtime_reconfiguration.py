"""Phase 9 system test (T89): Runtime circuit reconfiguration, validation & rollback."""

from __future__ import annotations

import pytest

from simulation.runtime.circuit_reconfiguration_manager import CircuitReconfigurationManager
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig


def test_runtime_reconfiguration_valid_change_and_rollback():
    mgr = CircuitReconfigurationManager()
    c1 = DynamicCircuitConfig(
        config_id="rc1",
        config_version="v4.0",
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    b1 = mgr.reconfigure(c1, safe_boundary=True)

    c2 = DynamicCircuitConfig(
        config_id="rc2",
        config_version="v4.1",
        distance=3,
        rounds=3,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    b2 = mgr.reconfigure(c2, safe_boundary=True)
    assert b2.logical_circuit_hash != b1.logical_circuit_hash

    with pytest.raises(RuntimeError):
        mgr.reconfigure(c1, safe_boundary=False)

    bad = DynamicCircuitConfig(
        config_id="rc_bad",
        config_version="v4.2",
        distance=3,
        rounds=0,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    with pytest.raises(Exception):
        mgr.reconfigure(bad, safe_boundary=True)

    assert mgr.active_config == c2
    assert mgr.audit_summary() == {"total_requests": 4, "accepted": 2, "rejected": 2}
