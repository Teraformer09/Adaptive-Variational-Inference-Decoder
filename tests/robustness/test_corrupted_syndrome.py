"""Phase 10 robustness test (T110): Corrupted syndrome records are rejected safely."""

from __future__ import annotations

import pytest

from simulation.stimulus.hardware.telemetry.syndrome_recorder import SyndromeRecorder


def test_corrupted_syndrome_missing_fields_rejected():
    rec = SyndromeRecorder()

    class _BadTraj:
        def to_inference_dict(self):
            return {"trajectory_id": "bad", "true_params": {"secret": 1}}

    with pytest.raises(ValueError, match="Forbidden ground-truth"):
        rec.record(_BadTraj())

    class _MissingTraj:
        def to_inference_dict(self):
            return {"trajectory_id": "incomplete"}

    with pytest.raises(ValueError, match="missing required"):
        rec.record(_MissingTraj())
