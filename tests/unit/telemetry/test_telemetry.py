"""T45 — Unit tests for telemetry adapters, timestamp sync, missing records & truth isolation."""

from pathlib import Path
import pytest

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule
from simulation.stimulus.hardware.telemetry.control_trace_recorder import ControlTraceRecorder
from simulation.stimulus.hardware.telemetry.ground_truth_recorder import GroundTruthRecorder
from simulation.stimulus.hardware.telemetry.syndrome_recorder import SyndromeRecorder
from simulation.stimulus.hardware.telemetry.timestamp_synchronizer import synchronize_control_and_syndrome


def test_telemetry_adapters_roundtrip_and_isolation() -> None:
    built = DynamicCircuitManager().build(DynamicCircuitConfig("tel", "1.0", distance=3, rounds=2))
    sched = build_pulse_schedule(built.circuit, seed=2027)
    crec = ControlTraceRecorder()
    crec.record_schedule(sched)
    by_r = crec.summarize_by_round()
    aligned, stats = synchronize_control_and_syndrome(by_r, [0, 1, 99])
    assert aligned[99] is None
    assert stats["missing_control_rounds"] == 1

    srec = SyndromeRecorder()
    assert srec.records == []

    grec = GroundTruthRecorder()
    grec.record(trajectory_id="t0", true_regime="R_P", true_params={"zz": 1.0}, logical_outcomes=[0])
    assert len(grec.export_for_evaluation_only()) == 1

    with pytest.raises(ValueError, match="Duplicate syndrome round"):
        synchronize_control_and_syndrome(by_r, [0, 0])
