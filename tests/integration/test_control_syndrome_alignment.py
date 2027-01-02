"""T59 — Integration: control/syndrome alignment under missing rounds & ambiguity."""

from simulation.stimulus.hardware.telemetry.timestamp_synchronizer import synchronize_control_and_syndrome
from avid.layer2.observation.observation_aligner import align_episode_observations
import numpy as np


def test_control_syndrome_alignment_fallback_on_missing_round() -> None:
    ctrl = {0: {"n_ops": 20, "n_2q_ops": 12, "n_overlapping_ops": 6, "mean_duration_s": 5e-7, "mean_delivered_cmd_ratio": 1.0}}
    aligned, stats = synchronize_control_and_syndrome(ctrl, [0, 1])
    assert stats["missing_control_rounds"] == 1
    syn = {
        "rounds": 2,
        "sX": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((2, 2, 4), dtype=np.uint8).tolist(),
    }
    obs = align_episode_observations(syn, aligned, enable_control=True)
    assert obs[0].used_mode == "joint_control_syndrome"
    assert obs[1].used_mode == "syndrome_only_fallback"
    assert obs[1].control_valid == 0.0
