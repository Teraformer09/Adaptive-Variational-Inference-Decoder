"""T56 — Integration: circuit gates -> pulse schedule timing, channels, overlaps & lineage."""

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule


def test_circuit_to_pulse_preserves_lineage_and_overlaps() -> None:
    built = DynamicCircuitManager().build(DynamicCircuitConfig("c2p", "4.0", distance=3, rounds=2))
    sched = build_pulse_schedule(built.circuit, circuit_version="4.0", seed=2027)
    assert sched.circuit_version == "4.0"
    assert sched.total_duration_s > 0.0
    assert any(len(op.concurrent_ops) > 0 for op in sched.operations)
    for op in sched.operations:
        assert op.t_end_s > op.t_start_s
        assert op.circuit_version == "4.0"
        assert "fault" not in op.to_dict()
