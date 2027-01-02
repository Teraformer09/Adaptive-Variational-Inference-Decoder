"""V4.2 unit test: Dynamic circuit manager change classes & mid-round rejection."""

from __future__ import annotations

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager


def test_dynamic_reconfiguration_change_classes_and_safety():
    mgr = DynamicCircuitManager()
    c0 = DynamicCircuitConfig("base", "v1", distance=3, rounds=2, schedule_mode="sequential_css")
    ok, b0, r0 = mgr.request_reconfiguration(c0, safe_boundary=True)
    assert ok is True and b0 is not None and r0["change_class"] == "topology"

    # Mid-round rejected
    ok_mid, _, r_mid = mgr.request_reconfiguration(c0, safe_boundary=False)
    assert ok_mid is False and r_mid["change_class"] == "mid_round_mutation"

    # Unverified gate replacement rejected
    ok_g, _, r_g = mgr.request_reconfiguration(c0, change_class="unverified_gate_replacement", safe_boundary=True)
    assert ok_g is False and r_g["change_class"] == "unverified_gate_replacement"

    # Schedule change accepted without topology rebuild
    c_sched = DynamicCircuitConfig("sched", "v2", distance=3, rounds=2, schedule_mode="interleaved_xz")
    ok_s, _, r_s = mgr.request_reconfiguration(c_sched, safe_boundary=True)
    assert ok_s is True and r_s["change_class"] == "gate_schedule" and r_s["requires_decoder_graph_rebuild"] is False

    # Topology change requires decoder graph rebuild
    c_d5 = DynamicCircuitConfig("d5", "v3", distance=5, rounds=2, schedule_mode="interleaved_xz")
    ok_5, _, r_5 = mgr.request_reconfiguration(c_d5, safe_boundary=True)
    assert ok_5 is True and r_5["change_class"] == "topology" and r_5["requires_decoder_graph_rebuild"] is True
