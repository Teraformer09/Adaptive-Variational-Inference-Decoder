"""V4 Test — Timestamp alignment & graceful fallback to syndrome-only."""

import pytest

from simulation.stimulus.telemetry.timestamp_synchronizer import synchronize_control_and_syndrome


def test_timestamp_sync_handles_missing_and_duplicates() -> None:
    ctrl = {0: {"n_ops": 10}, 2: {"n_ops": 12}, 5: {"n_ops": 4}}
    aligned, stats = synchronize_control_and_syndrome(ctrl, [0, 1, 2])
    assert aligned[0] is not None
    assert aligned[1] is None
    assert stats == {"matched_rounds": 2, "missing_control_rounds": 1, "extra_control_rounds": 1}

    with pytest.raises(ValueError, match="Duplicate syndrome round"):
        synchronize_control_and_syndrome(ctrl, [0, 0])
