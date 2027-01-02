"""Logical Error Evaluator using Min-Sum BP + X/Z Fusion (AVID V4)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import CodeProfile
from experiments.evaluation.statistical_analysis import wilson_95


def evaluate_decoded_episode(
    profile: CodeProfile,
    syndrome_dict: Dict[str, object],
    logical_outcomes: list[int],
    weights_q7_8: np.ndarray,
    *,
    max_iter: int = 5,
) -> Dict[str, object]:
    dx = np.asarray(syndrome_dict["dX"], dtype=np.uint8)[:, -1, :]
    dz = np.asarray(syndrome_dict["dZ"], dtype=np.uint8)[:, -1, :]
    n_shots = len(logical_outcomes)
    z_fail = 0
    x_fail = 0
    conv_x = 0
    conv_z = 0
    for i in range(n_shots):
        res = decode_xz_fusion(profile, dx[i], dz[i], weights_q7_8, weights_q7_8, max_iter=max_iter)
        if res["converged_x"]:
            conv_x += 1
        if res["converged_z"]:
            conv_z += 1
        if (int(logical_outcomes[i]) ^ int(res["flip_logical_x"])) != 0:
            z_fail += 1
        if int(res["flip_logical_z"]) != 0:
            x_fail += 1
    return {
        "n_shots": n_shots,
        "z_ler": float(z_fail / n_shots) if n_shots else 0.0,
        "x_ler": float(x_fail / n_shots) if n_shots else 0.0,
        "z_ler_wilson95": list(wilson_95(z_fail, n_shots)),
        "x_ler_wilson95": list(wilson_95(x_fail, n_shots)),
        "bp_converged_x_rate": float(conv_x / n_shots) if n_shots else 0.0,
        "bp_converged_z_rate": float(conv_z / n_shots) if n_shots else 0.0,
    }
