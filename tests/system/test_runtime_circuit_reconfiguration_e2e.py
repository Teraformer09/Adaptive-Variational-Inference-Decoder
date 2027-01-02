"""V4.2 system test (§19.3): Runtime circuit reconfiguration E2E & rollback."""

from __future__ import annotations

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager


def test_runtime_circuit_reconfiguration_e2e():
    mgr = DynamicCircuitManager()
    c0 = DynamicCircuitConfig("r0", "v1", distance=3, rounds=2, schedule_mode="sequential_css")
    ok0, b0, r0 = mgr.request_reconfiguration(c0, safe_boundary=True, reason="init")
    assert ok0 is True and b0 is not None

    # Rejected mid-round mutation preserves active circuit
    ok_bad, _, _ = mgr.request_reconfiguration(
        DynamicCircuitConfig("r_mid", "v2", distance=5, rounds=2), safe_boundary=False, reason="mid_round"
    )
    assert ok_bad is False and mgr.active_config == c0

    # Schedule change updates circuit hash cleanly
    c1 = DynamicCircuitConfig("r1", "v2", distance=3, rounds=2, schedule_mode="hook_mitigated_order")
    ok1, b1, r1 = mgr.request_reconfiguration(c1, safe_boundary=True, reason="hook_mitigation")
    assert ok1 is True and b1 is not None and r1["change_class"] == "gate_schedule"
    assert b1.logical_circuit_hash != b0.logical_circuit_hash
