"""Inspect commanded vs delivered pulse control trace summary (AVID V4)."""

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule
from simulation.stimulus.telemetry.control_trace_recorder import ControlTraceRecorder


def main() -> None:
    built = DynamicCircuitManager().build(DynamicCircuitConfig("inspect", "v4.0", distance=3, rounds=2))
    sched = build_pulse_schedule(built.circuit, seed=2026)
    rec = ControlTraceRecorder()
    rec.record_schedule(sched)
    print(f"total_ops={len(rec.records)}, total_dur_us={sched.total_duration_s*1e6:.2f}")
    for r, s in rec.summarize_by_round().items():
        print(f"  round={r}: ops={s['n_ops']}, 2q={s['n_2q_ops']}, overlap={s['n_overlapping_ops']}, deliv/cmd={s['mean_delivered_cmd_ratio']:.4f}")


if __name__ == "__main__":
    main()
