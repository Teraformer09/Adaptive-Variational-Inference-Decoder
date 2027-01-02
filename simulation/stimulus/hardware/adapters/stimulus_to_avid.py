"""
Stimulus-to-AVID Adapter (Layer 1 — WP 3.2).

Converts bit-arrays of per-round `sX`/`sZ` checks into integer syndrome masks
(strictly avoiding truncation for d=5 where masks are 12-bit integers!) and
attaches packet-version metadata (`v1` only for d=3; `v2` for d=3 & d=5).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from simulation.stimulus.hardware.adapters.result_to_trajectory import SyndromeTrajectory


def bits_to_mask(bits: np.ndarray) -> int:
    val = 0
    for idx, b in enumerate(np.asarray(bits, dtype=np.uint8)):
        if int(b) & 1:
            val |= 1 << idx
    return int(val)


def trajectory_to_avid_shot_stream(
    traj: SyndromeTrajectory,
    *,
    shot_index: int = 0,
    epoch_id: int = 0,
) -> Dict[str, object]:
    if not (0 <= shot_index < len(traj.shot_ids)):
        raise IndexError(f"shot_index {shot_index} out of range [0, {len(traj.shot_ids)})")
    sx_masks: List[int] = [bits_to_mask(traj.sX[shot_index, r]) for r in range(traj.rounds)]
    sz_masks: List[int] = [bits_to_mask(traj.sZ[shot_index, r]) for r in range(traj.rounds)]
    valid_flags: List[int] = [int(traj.valid_flags[shot_index, r]) for r in range(traj.rounds)]
    return {
        "trajectory_id": traj.trajectory_id,
        "shot_id": int(traj.shot_ids[shot_index]),
        "distance": traj.distance,
        "n_x_checks": traj.n_x_checks,
        "n_z_checks": traj.n_z_checks,
        "epoch_id": int(epoch_id),
        "round_ids": traj.round_ids[shot_index].tolist(),
        "s_x_masks": sx_masks,
        "s_z_masks": sz_masks,
        "valid_flags": valid_flags,
        "packet_v1_eligible": traj.distance == 3 and traj.n_x_checks == 4 and traj.n_z_checks == 4,
        "packet_v2_required": traj.distance > 3 or traj.n_x_checks > 4 or traj.n_z_checks > 4,
    }
