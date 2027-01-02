"""X/Z Decoder Fusion keeping separate CSS bases intact (mirrors FPGA fast path)."""

from __future__ import annotations

import numpy as np

from decoder.bp_decoder import decode_min_sum_bp
from simulation.reference.code_model.code_registry import CodeProfile


def decode_xz_fusion(
    profile: CodeProfile,
    s_x: np.ndarray,
    s_z: np.ndarray,
    weights_x_q7_8: np.ndarray,
    weights_z_q7_8: np.ndarray,
    *,
    max_iter: int = 5,
) -> dict[str, object]:
    corr_z, ok_x = decode_min_sum_bp(profile.code.Hx, s_x, weights_z_q7_8, max_iter=max_iter)
    corr_x, ok_z = decode_min_sum_bp(profile.code.Hz, s_z, weights_x_q7_8, max_iter=max_iter)
    return {
        "corr_z": corr_z,
        "corr_x": corr_x,
        "converged_x": ok_x,
        "converged_z": ok_z,
        "flip_logical_z": int(np.dot(profile.code.logical_X[0], corr_z) % 2),
        "flip_logical_x": int(np.dot(profile.code.logical_Z[0], corr_x) % 2),
    }
