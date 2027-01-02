"""
Stage 3 Experiment Orchestrator (Layer 1 — WP 3.4 & 3.5, Gates G6 & G7).

Feeds matched `SyndromeTrajectory` records into three software-boundary
decoder configurations (`static_uniform`, `calibration_initialized`,
`adaptive_online`), packs validated v1/v2 packets, reports separate X/Z
logical-defect estimates with Wilson 95% CIs over independent trajectories,
and explicitly marks `rtl_d5_supported = False`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from simulation.packet.packet_codec_v1 import encode_d3_v1_stream
from simulation.packet.packet_codec_v2 import SyndromePacketV2, encode_stream_v2
from simulation.packet.packet_contract_validator import validate_packet_bytes
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.adapters.circuit_to_stimulus import (
    generate_circuit_stimulus_trajectory,
)
from simulation.stimulus.hardware.adapters.result_to_trajectory import SyndromeTrajectory
from simulation.stimulus.hardware.adapters.stimulus_to_avid import trajectory_to_avid_shot_stream
from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.manifests.experiment_manifest import _safe_git_sha, _software_versions


def wilson_ci_95(successes: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def _build_single_fault_syndrome_table(H: np.ndarray) -> Dict[Tuple[int, ...], int]:
    """Map single-qubit syndrome signatures to data-qubit indices for the software proxy."""
    table: Dict[Tuple[int, ...], int] = {tuple(0 for _ in range(H.shape[0])): -1}
    for q in range(H.shape[1]):
        sig = tuple(int(v) for v in H[:, q])
        table.setdefault(sig, q)
    return table


def _eval_software_decoder_config(
    trajectories: Sequence[SyndromeTrajectory],
    *,
    config_name: str,
    prior_p: float,
) -> Dict[str, Any]:
    """
    Lightweight matched software-boundary CSS proxy decoder evaluating X- and Z-basis
    logical-defect rates separately across independent trajectories.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty")
    profile = load_code_profile(trajectories[0].distance)
    tbl_x = _build_single_fault_syndrome_table(profile.code.Hx)
    tbl_z = _build_single_fault_syndrome_table(profile.code.Hz)
    lx = profile.code.logical_X[0]
    lz = profile.code.logical_Z[0]

    traj_x_rates: List[float] = []
    traj_z_rates: List[float] = []
    total_shots = 0
    total_x_err = 0
    total_z_err = 0
    weight_commits = 0
    p_est = float(np.clip(prior_p, 1.0e-5, 0.49))

    for traj in trajectories:
        truth = traj.to_truth_sidecar_dict()
        logical_truth = truth["logical_outcomes"] if truth is not None else [0] * len(traj.shot_ids)
        n_s = len(traj.shot_ids)
        tx_err = 0
        tz_err = 0
        obs_rate_acc = 0.0

        for i in range(n_s):
            # Final-round detection event vector
            dx_vec = traj.dX[i, -1]
            dz_vec = traj.dZ[i, -1]
            obs_rate_acc += float(np.mean(np.concatenate([dx_vec, dz_vec])))

            # Single-qubit lookup weighted by current prior (adaptive updates prior threshold)
            sig_x = tuple(int(v) for v in dx_vec)
            sig_z = tuple(int(v) for v in dz_vec)
            q_z = tbl_x.get(sig_x, -1)
            q_x = tbl_z.get(sig_z, -1)

            pred_flip_x = int(lz[q_x]) if (q_x >= 0 and p_est >= 0.001) else 0
            pred_flip_z = int(lx[q_z]) if (q_z >= 0 and p_est >= 0.001) else 0

            true_l = int(logical_truth[i])
            if traj.logical_basis == "Z":
                if (true_l ^ pred_flip_x) != 0:
                    tz_err += 1
                if pred_flip_z != 0:
                    tx_err += 1
            else:
                if (true_l ^ pred_flip_z) != 0:
                    tx_err += 1
                if pred_flip_x != 0:
                    tz_err += 1

        if config_name == "adaptive_online" and n_s > 0:
            mean_obs = obs_rate_acc / n_s
            p_est = float(np.clip(0.5 * p_est + 0.5 * mean_obs, 1.0e-5, 0.49))
            weight_commits += 1

        traj_x_rates.append(tx_err / n_s if n_s else 0.0)
        traj_z_rates.append(tz_err / n_s if n_s else 0.0)
        total_shots += n_s
        total_x_err += tx_err
        total_z_err += tz_err

    # Report Wilson 95% CI over independent trajectory count (not raw shot count!)
    n_ind = len(trajectories)
    x_fail_trajs = sum(1 for r in traj_x_rates if r > 0.0)
    z_fail_trajs = sum(1 for r in traj_z_rates if r > 0.0)

    return {
        "config_name": config_name,
        "decoder_boundary": "software_css_lookup_proxy",
        "prior_p_final": p_est,
        "weight_commits": weight_commits,
        "n_independent_trajectories": n_ind,
        "total_shots": total_shots,
        "x_ler_mean_over_trajectories": float(np.mean(traj_x_rates)),
        "z_ler_mean_over_trajectories": float(np.mean(traj_z_rates)),
        "x_ler_pooled_shots": float(total_x_err / total_shots) if total_shots else 0.0,
        "z_ler_pooled_shots": float(total_z_err / total_shots) if total_shots else 0.0,
        "x_traj_nonzero_wilson95": list(wilson_ci_95(x_fail_trajs, n_ind)),
        "z_traj_nonzero_wilson95": list(wilson_ci_95(z_fail_trajs, n_ind)),
    }


def run_stage3_experiment(
    distance: int,
    calibration: HardwareCalibration,
    *,
    seeds: Sequence[int] = (2026, 2027, 2028),
    rounds: int = 2,
    shots_per_seed: int = 64,
    logical_basis: str = "Z",
) -> Dict[str, Any]:
    trajectories: List[SyndromeTrajectory] = []
    packet_checks: List[Dict[str, object]] = []

    for idx, sd in enumerate(seeds):
        traj = generate_circuit_stimulus_trajectory(
            distance,
            calibration,
            trajectory_id=f"d{distance}_traj_{idx}_s{sd}",
            rounds=rounds,
            shots=shots_per_seed,
            seed=int(sd),
            logical_basis=logical_basis,
        )
        trajectories.append(traj)

        shot0 = trajectory_to_avid_shot_stream(traj, shot_index=0, epoch_id=idx)
        v2_pkts = [
            SyndromePacketV2(
                s_x=sx,
                s_z=sz,
                distance=distance,
                n_check_x=traj.n_x_checks,
                n_check_z=traj.n_z_checks,
                seq_id=r,
                epoch_id=idx,
            )
            for r, (sx, sz) in enumerate(zip(shot0["s_x_masks"], shot0["s_z_masks"]))
        ]
        v2_bytes = encode_stream_v2(v2_pkts, include_header=True)
        chk: Dict[str, object] = {
            "trajectory_id": traj.trajectory_id,
            "v2_validation": validate_packet_bytes(v2_bytes, version=2, has_header=True),
        }
        if distance == 3:
            v1_bytes = encode_d3_v1_stream(
                shot0["s_x_masks"], shot0["s_z_masks"], distance=3, start_seq_id=0, epoch_id=idx
            )
            chk["v1_validation"] = validate_packet_bytes(v1_bytes, version=1)
        packet_checks.append(chk)

    # Derive calibration-initialized prior from snapshot (no fabricated crosstalk)
    gate_errs = [g.error_rate for g in calibration.gate_properties if g.error_rate is not None and len(g.qubits) == 2]
    cal_prior = float(np.mean(gate_errs)) if gate_errs else 0.01

    configs = [
        _eval_software_decoder_config(trajectories, config_name="static_uniform", prior_p=0.01),
        _eval_software_decoder_config(trajectories, config_name="calibration_initialized", prior_p=cal_prior),
        _eval_software_decoder_config(trajectories, config_name="adaptive_online", prior_p=cal_prior),
    ]

    return {
        "manifest_type": "stage3_experiment_manifest_v1",
        "source_git_sha": _safe_git_sha(),
        "software_versions": _software_versions(),
        "profile_id": f"rotated_surface_d{distance}",
        "distance": distance,
        "execution_class": "hardware-informed simulation",
        "rtl_support_boundary": {
            "d3_rtl_existing_v1_contract": distance == 3,
            "d5_rtl_supported": False,
            "evaluation_mode": "software_boundary_only",
        },
        "packet_v2_approval_status": "proposed_candidate_contract_pending_rtl_review",
        "calibration_snapshot_hash": calibration.snapshot_hash,
        "n_independent_trajectories": len(trajectories),
        "rounds": rounds,
        "shots_per_seed": shots_per_seed,
        "seeds": [int(s) for s in seeds],
        "trajectory_hashes": [t.trajectory_hash for t in trajectories],
        "truth_sidecar_separated": all(t.truth_sidecar is not None for t in trajectories),
        "packet_roundtrip_checks": packet_checks,
        "matched_decoder_comparison": configs,
    }
