"""Phase 10 robustness test (T111): Timestamp jitter & missing round alignment tracking."""

from __future__ import annotations

from simulation.stimulus.hardware.telemetry.timestamp_synchronizer import synchronize_control_and_syndrome


def test_timestamp_jitter_and_gaps_flagged():
    ctrl = {
        0: {"n_ops": 16, "n_2q_ops": 8, "n_overlapping_ops": 2, "mean_duration_s": 5e-7, "mean_delivered_cmd_ratio": 1.0},
        2: {"n_ops": 16, "n_2q_ops": 8, "n_overlapping_ops": 3, "mean_duration_s": 5.3e-7, "mean_delivered_cmd_ratio": 0.97},
    }
    aligned, stats = synchronize_control_and_syndrome(ctrl, [0, 1, 2])
    assert aligned[0] is not None
    assert aligned[1] is None
    assert aligned[2] is not None
    assert stats["aligned_rounds"] == 2
    assert stats["missing_control_rounds"] == 1
