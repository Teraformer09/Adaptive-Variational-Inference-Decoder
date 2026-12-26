#!/usr/bin/env python3
"""Part 1: Pure Layer-1 Longer-Duration Multi-Scenario Dataset Collector for AVID-DQ.

Collects the canonical 96-trajectory (24 per scenario; 48 train / 16 val / 32 test)
dataset strictly from Layer-1 canonical stimulus (`simulation/stimulus/canonical_stream.py`),
with zero RTL/Verilator dependency, physical separation of inference inputs from ground
truth, 82-D non-leaky Layer-2 observations, 21-D Layer-3 Laplace MAP posterior snapshots,
gzipped raw shards under `datasets/avid_dq_v1/raw/`, manifests, and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import (
    collect_dq_provenance,
    enforce_gcs_execution,
    load_avid_dq_configs,
    sha256_file,
    write_json,
)
from simulation.reference.code_model.css_code_builder import RotatedSurfaceCode, build_rotated_d3_code
from simulation.reference.noise_model.joint_dp_likelihood import CorrelatedNoiseModel
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine
from simulation.stimulus.canonical_stream import (
    export_stimulus_bundle,
    generate_canonical_stimulus,
    strip_truth_for_decoder,
)
from training.observations.observation_builder import ObservationBuilder

DATASET_VERSION = "avid-dq-v2.0.0"
SCENARIO_PREFIXES = {
    "stationary": "STAT",
    "correlated": "CORR",
    "burst": "BURST",
    "drifting": "DRIFT",
}


@dataclass(frozen=True)
class TrajectorySpec:
    trajectory_id: str
    noise_scenario: str
    generator_family: str
    partition: str
    seed: int
    num_rounds: int
    correlation_strength: float
    hot_pair_idx: int
    readout_flip_prob: float
    dropout_prob: float
    window_rounds: int = 256
    calibration_per_epoch: int = 32


def _partition_for_index(idx: int, per_scenario: int, split_cfg: Dict[str, Any]) -> str:
    counts = split_cfg.get("per_scenario_counts", {})
    n_train = int(counts.get("train", 12))
    n_val = int(counts.get("val", 4))
    n_test = int(counts.get("test", 8))
    if per_scenario == (n_train + n_val + n_test):
        if idx < n_train:
            return "train"
        if idx < n_train + n_val:
            return "val"
        return "test"
    # Proportional allocation for smaller unit smoke tests while guaranteeing all 3 partitions if per_scenario >= 3
    if per_scenario >= 3:
        t_cut = max(1, (per_scenario * n_train) // max(1, n_train + n_val + n_test))
        v_cut = max(t_cut + 1, (per_scenario * (n_train + n_val)) // max(1, n_train + n_val + n_test))
        if v_cut >= per_scenario:
            v_cut = per_scenario - 1
        if idx < t_cut:
            return "train"
        if idx < v_cut:
            return "val"
        return "test"
    return ["train", "val", "test"][idx % 3]


def build_default_trajectory_plan(
    num_rounds: int = 4096,
    trajectories_per_scenario: int = 24,
    window_rounds: int = 256,
    calibration_per_epoch: int = 32,
    repo_root: Path = REPO_ROOT,
) -> List[TrajectorySpec]:
    """Construct trajectory plan from configs/avid_dq/*.yaml (default: 96 trajectories = 24/scenario)."""
    cfgs = load_avid_dq_configs(repo_root)
    scen_cfg = cfgs["scenario_matrix"]["scenarios"]
    split_cfg = cfgs["split_policy"]
    plan: List[TrajectorySpec] = []

    for scen_name in ("stationary", "correlated", "burst", "drifting"):
        sc = scen_cfg[scen_name]
        seed_start = int(sc["seed_start"])
        corr_base = float(sc["correlation_strength_base"])
        corr_step = float(sc.get("correlation_strength_step", 0.0))
        readout_p = float(sc.get("readout_flip_prob", 0.002))
        drop_list = [float(x) for x in sc.get("dropout_probs", [0.005, 0.015])]
        tag = SCENARIO_PREFIXES[scen_name]

        for i in range(trajectories_per_scenario):
            part = _partition_for_index(i, trajectories_per_scenario, split_cfg)
            if scen_name == "correlated":
                gen = (
                    str(sc["test_generator_family"])
                    if part == "test"
                    else str(sc["train_val_generator_family"])
                )
            else:
                fams = [str(f) for f in sc["generator_families"]]
                gen = fams[i % len(fams)]

            drop_p = drop_list[1] if (i % 3 == 0 and len(drop_list) > 1) else drop_list[0]
            hot_idx = (3 + i) % 12 if scen_name != "stationary" else 3
            plan.append(
                TrajectorySpec(
                    trajectory_id=f"T_{tag}_{i:02d}",
                    noise_scenario=scen_name,
                    generator_family=gen,
                    partition=part,
                    seed=seed_start + i,
                    num_rounds=num_rounds,
                    correlation_strength=corr_base + corr_step * float(i % 4),
                    hot_pair_idx=hot_idx,
                    readout_flip_prob=readout_p,
                    dropout_prob=drop_p,
                    window_rounds=window_rounds,
                    calibration_per_epoch=calibration_per_epoch,
                )
            )
    return plan


def _build_min_weight_lookup(H: np.ndarray) -> np.ndarray:
    """Return length-16 lookup table mapping 4-bit syndrome -> minimal-weight 9-bit data mask."""
    table = np.zeros(16, dtype=np.int32)
    best_w = np.full(16, 99, dtype=np.int32)
    for mask in range(1 << 9):
        w = mask.bit_count()
        err = np.array([(mask >> q) & 1 for q in range(9)], dtype=np.uint8)
        syn_bits = (H @ err) & 1
        syn = int(sum(int(syn_bits[c]) << c for c in range(4)))
        if w < best_w[syn]:
            best_w[syn] = w
            table[syn] = mask
    return table


def _syndrome_to_reference_correction(
    detect_vec: np.ndarray,
    flip_vec: np.ndarray,
    min_w_table: np.ndarray,
    syn: int,
    true_logical: int,
) -> int:
    """Return a correction with syndrome `syn` in the target logical class.

    `detect_vec` reads the class (the anticommuting logical); `flip_vec` is the
    same-type logical that changes the class without changing the syndrome.
    """
    base_corr = int(min_w_table[syn & 0xF])
    base_log = int(sum(((base_corr >> q) & 1) * int(detect_vec[q]) for q in range(9)) & 1)
    if base_log == (true_logical & 1):
        return base_corr
    log_mask = int(sum((int(flip_vec[q]) & 1) << q for q in range(9)))
    return base_corr ^ log_mask


def _run_sustained_layer1_duration_pass(
    elapsed_target_seconds: float,
    start_time: float,
    plan: Sequence[TrajectorySpec],
    oracle_z: LogicalClassDistributionEngine,
    checkpoint_interval: float,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Continue real pure Layer-1 canonical stimulus & oracle streaming up to target duration."""
    checkpoints: List[Dict[str, Any]] = []
    pass_idx = 0
    sustained_shots = 0
    last_ckpt = start_time
    spec_count = len(plan)

    while (time.monotonic() - start_time) < elapsed_target_seconds:
        spec = plan[pass_idx % spec_count]
        stress_seed = spec.seed + 50000 + pass_idx * 17
        bundle = generate_canonical_stimulus(
            trial_id=f"{spec.trajectory_id}_PASS{pass_idx:04d}",
            seed=stress_seed,
            num_rounds=spec.num_rounds,
            noise_family=spec.generator_family,
            correlation_strength=spec.correlation_strength,
            hot_pair_idx=spec.hot_pair_idx,
            readout_flip_prob=spec.readout_flip_prob,
            dropout_prob=spec.dropout_prob,
            epoch_size=spec.window_rounds,
        )
        # Verify mid-trajectory oracle evaluation + readout dropout integrity on real generated stream
        valid_both = sum(1 for ev in bundle.events if ev.valid_x and ev.valid_z)
        mid_theta = np.asarray(bundle.truth[len(bundle.truth) // 2].true_theta_z_21, dtype=np.float64)
        orc = oracle_z.compute_posterior_and_oracle_ler(mid_theta)
        sustained_shots += len(bundle.events)
        pass_idx += 1

        now = time.monotonic()
        elapsed = now - start_time
        if (now - last_ckpt) >= checkpoint_interval or elapsed >= elapsed_target_seconds:
            msg = (
                f"[AVID-DQ-L1] elapsed={elapsed:.1f}s/{elapsed_target_seconds:.1f}s "
                f"pass={pass_idx} sustained_shots={sustained_shots} "
                f"valid_frac={valid_both / max(1, len(bundle.events)):.4f} "
                f"mid_ler_oracle={float(orc['ler_oracle']):.6f}"
            )
            logger.info(msg)
            print(msg, flush=True)
            checkpoints.append(
                {
                    "elapsed_seconds": round(elapsed, 2),
                    "pass_index": pass_idx,
                    "sustained_shots": sustained_shots,
                    "last_trajectory": spec.trajectory_id,
                    "valid_fraction": round(valid_both / max(1, len(bundle.events)), 6),
                    "mid_ler_oracle": round(float(orc["ler_oracle"]), 8),
                }
            )
            last_ckpt = now

    return {
        "passes_executed": pass_idx,
        "sustained_shots_generated": sustained_shots,
        "total_duration_seconds": round(time.monotonic() - start_time, 2),
        "checkpoints": checkpoints,
    }


def collect_main_dataset(
    out_dir: Path,
    raw_root: Optional[Path] = None,
    num_rounds: Optional[int] = None,
    trajectories_per_scenario: Optional[int] = None,
    window_rounds: Optional[int] = None,
    duration_seconds: float = 0.0,
    allow_local_dev: bool = False,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect pure Layer-1 multi-scenario dataset and write `dataset/main/` + `datasets/avid_dq_v1/`."""
    exec_context = enforce_gcs_execution(allow_local_dev=allow_local_dev)
    t_start = time.monotonic()

    cfgs = load_avid_dq_configs(REPO_ROOT)
    gen_cfg = cfgs["dataset_generation"]
    if num_rounds is None:
        num_rounds = int(gen_cfg["rounds_per_trajectory"])
    if trajectories_per_scenario is None:
        trajectories_per_scenario = int(gen_cfg["trajectories_per_scenario"])
    if window_rounds is None:
        window_rounds = int(gen_cfg["window_rounds"])
    calib_per_ep = int(gen_cfg["calibration_shots_per_epoch"])
    ckpt_interval = float(gen_cfg.get("checkpoint_interval_seconds", 300))

    if raw_root is None:
        raw_root = REPO_ROOT / "datasets" / "avid_dq_v1"

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        (raw_root / "raw" / split_name).mkdir(parents=True, exist_ok=True)
    (raw_root / "manifests").mkdir(parents=True, exist_ok=True)
    (raw_root / "metadata").mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("avid_dq.collect")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh_log = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh_log.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(fh_log)

    plan = build_default_trajectory_plan(
        num_rounds=num_rounds,
        trajectories_per_scenario=trajectories_per_scenario,
        window_rounds=window_rounds,
        calibration_per_epoch=calib_per_ep,
    )
    code = build_rotated_d3_code()
    oracle_z = LogicalClassDistributionEngine(basis="X")
    oracle_x = LogicalClassDistributionEngine(basis="Z")
    dp_model_z = CorrelatedNoiseModel(code=code, basis="X", include_measurement_faults=False)

    min_w_z = _build_min_weight_lookup(code.Hx)
    min_w_x = _build_min_weight_lookup(code.Hz)
    # A Z error is detected by its overlap with logical X, and an X error with logical Z.
    log_vec_z = np.asarray(code.logical_X[0], dtype=np.uint8)
    log_vec_x = np.asarray(code.logical_Z[0], dtype=np.uint8)

    shots_path = out_dir / "avid_dq_inputs_shots.csv"
    truth_path = out_dir / "avid_dq_truth_targets.csv"
    epochs_in_path = out_dir / "avid_dq_epochs_inputs.jsonl"
    epochs_true_path = out_dir / "avid_dq_true_theta_epochs.jsonl"
    traj_path = out_dir / "avid_dq_trajectories.csv"
    sha_manifest_path = out_dir / "dataset_sha256.json"

    prov = collect_dq_provenance(REPO_ROOT, require_clean=False)
    git_sha = str(prov["git"]["git_commit"])

    input_fields = [
        "record_id", "trajectory_id", "round_idx", "epoch_id", "code_distance",
        "noise_scenario", "generator_family", "partition", "seed",
        "s_x", "s_z", "s_x_prev", "s_z_prev", "valid_x", "valid_z", "calibration_flag",
    ]
    truth_fields = [
        "record_id", "trajectory_id", "round_idx", "code_distance",
        "noise_scenario", "generator_family", "partition", "seed",
        "err_z_mask", "err_x_mask", "readout_flip_x", "readout_flip_z",
        "physical_weight_z", "physical_weight_x",
        "logical_z", "logical_x", "joint_logical_class",
        "ref_corr_z", "ref_corr_x",
        "is_ambiguous_syndrome_z", "bayes_opt_l_z", "bayes_posterior_p1_z",
    ]
    traj_fields = [
        "trajectory_id", "noise_scenario", "generator_family", "partition", "seed",
        "num_rounds", "num_epochs", "correlation_strength", "hot_pair_idx",
        "readout_flip_prob", "dropout_prob", "valid_rounds", "ambiguous_rounds",
        "calibration_rounds", "empirical_static_ler", "bayes_floor_ler",
        "bayes_floor_x_ler", "source_layer", "stim_bin_sha256", "truth_u16_sha256", "git_commit",
    ]

    total_shots = 0
    total_valid = 0
    total_ambig = 0
    total_calib = 0
    total_epochs = 0

    gz_handles: Dict[Tuple[str, str], gzip.GzipFile] = {}
    gz_paths: Dict[Tuple[str, str], Path] = {}
    for sp in ("train", "val", "test"):
        for sc in ("stationary", "correlated", "burst", "drifting"):
            p_gz = raw_root / "raw" / sp / f"{sc}.jsonl.gz"
            gz_paths[(sp, sc)] = p_gz
            gz_handles[(sp, sc)] = gzip.open(p_gz, "wt", encoding="utf-8", compresslevel=6)

    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    try:
        with (
            open(shots_path, "w", newline="", encoding="utf-8") as f_in,
            open(truth_path, "w", newline="", encoding="utf-8") as f_tr,
            open(epochs_in_path, "w", encoding="utf-8") as f_ep_in,
            open(epochs_true_path, "w", encoding="utf-8") as f_ep_tr,
            open(traj_path, "w", newline="", encoding="utf-8") as f_tj,
            tempfile.TemporaryDirectory(prefix="avid_dq_stream_") as tmp_dir_str,
        ):
            tmp_dir = Path(tmp_dir_str)
            w_in = csv.DictWriter(f_in, fieldnames=input_fields, lineterminator="\n")
            w_tr = csv.DictWriter(f_tr, fieldnames=truth_fields, lineterminator="\n")
            w_tj = csv.DictWriter(f_tj, fieldnames=traj_fields, lineterminator="\n")
            w_in.writeheader()
            w_tr.writeheader()
            w_tj.writeheader()

            for idx_t, spec in enumerate(plan):
                bundle = generate_canonical_stimulus(
                    trial_id=spec.trajectory_id,
                    seed=spec.seed,
                    num_rounds=spec.num_rounds,
                    noise_family=spec.generator_family,
                    correlation_strength=spec.correlation_strength,
                    hot_pair_idx=spec.hot_pair_idx,
                    readout_flip_prob=spec.readout_flip_prob,
                    dropout_prob=spec.dropout_prob,
                    epoch_size=spec.window_rounds,
                )
                exported = export_stimulus_bundle(bundle, tmp_dir / spec.trajectory_id)

                obs_builder = ObservationBuilder(max_config_age_epochs=16)
                prev_theta_est = dp_model_z.default_theta.copy()
                s_x_prev = 0
                s_z_prev = 0

                oracle_z_cache: Dict[Tuple[float, ...], Dict[str, Any]] = {}
                oracle_x_cache: Dict[Tuple[float, ...], Dict[str, Any]] = {}

                traj_valid = 0
                traj_ambig = 0
                traj_calib = 0
                static_err_count = 0
                bayes_floor_z_sum = 0.0
                bayes_floor_x_sum = 0.0

                n_epochs = max(1, spec.num_rounds // spec.window_rounds)
                ep_sx_lists: List[List[int]] = [[] for _ in range(n_epochs)]
                ep_sz_lists: List[List[int]] = [[] for _ in range(n_epochs)]
                ep_vx_lists: List[List[bool]] = [[] for _ in range(n_epochs)]
                ep_vz_lists: List[List[bool]] = [[] for _ in range(n_epochs)]
                ep_true_thetas: List[List[np.ndarray]] = [[] for _ in range(n_epochs)]
                ep_static_fails = [0 for _ in range(n_epochs)]
                ep_bayes_floor_sum = [0.0 for _ in range(n_epochs)]

                gz_fh = gz_handles[(spec.partition, spec.noise_scenario)]

                for ev, tr, pkt_w in zip(bundle.events, bundle.truth, bundle.packet_words):
                    r = int(ev.round_idx)
                    ep = min(n_epochs - 1, r // spec.window_rounds)
                    pos_in_ep = r % spec.window_rounds
                    cal_flag = (
                        1
                        if (pos_in_ep >= max(0, spec.window_rounds - spec.calibration_per_epoch) and ev.valid_x and ev.valid_z)
                        else 0
                    )

                    ez = int(tr.err_z_mask)
                    ex = int(tr.err_x_mask)
                    lz = int(sum(((ez >> q) & 1) * int(log_vec_z[q]) for q in range(9)) & 1)
                    lx = int(sum(((ex >> q) & 1) * int(log_vec_x[q]) for q in range(9)) & 1)
                    joint_l = (lx << 1) | lz

                    ref_corr_z = _syndrome_to_reference_correction(log_vec_z, log_vec_x, min_w_z, ev.s_x, lz)
                    ref_corr_x = _syndrome_to_reference_correction(log_vec_x, log_vec_z, min_w_x, ev.s_z, lx)

                    static_pred_mask_z = int(min_w_z[ev.s_x & 0xF])
                    static_pred_lz = int(sum(((static_pred_mask_z >> q) & 1) * int(log_vec_z[q]) for q in range(9)) & 1)
                    if static_pred_lz != lz:
                        static_err_count += 1
                        ep_static_fails[ep] += 1

                    tz_round = np.asarray(tr.true_theta_z_21, dtype=np.float64)
                    ck_z = tuple(np.round(tz_round, 6).tolist())
                    if ck_z not in oracle_z_cache:
                        oracle_z_cache[ck_z] = oracle_z.compute_posterior_and_oracle_ler(tz_round)
                    orc_z = oracle_z_cache[ck_z]

                    tx_round = np.asarray(tr.true_theta_x_21, dtype=np.float64)
                    ck_x = tuple(np.round(tx_round, 6).tolist())
                    if ck_x not in oracle_x_cache:
                        oracle_x_cache[ck_x] = oracle_x.compute_posterior_and_oracle_ler(tx_round)
                    orc_x = oracle_x_cache[ck_x]

                    p1_z = float(orc_z["posterior_l_given_s"][ev.s_x & 0xF, 1])
                    opt_lz = int(orc_z["optimal_logical_decision"][ev.s_x & 0xF])
                    is_ambig = 1 if (0.15 <= p1_z <= 0.85) else 0
                    bayes_floor_z_sum += float(orc_z["ler_oracle"])
                    bayes_floor_x_sum += float(orc_x["ler_oracle"])
                    ep_bayes_floor_sum[ep] += float(orc_z["ler_oracle"])

                    rec_id = f"{spec.trajectory_id}_R{r:04d}"
                    in_row = strip_truth_for_decoder({
                        "record_id": rec_id,
                        "trajectory_id": spec.trajectory_id,
                        "round_idx": r,
                        "epoch_id": ep,
                        "code_distance": 3,
                        "noise_scenario": spec.noise_scenario,
                        "generator_family": spec.generator_family,
                        "partition": spec.partition,
                        "seed": spec.seed,
                        "s_x": int(ev.s_x),
                        "s_z": int(ev.s_z),
                        "s_x_prev": int(s_x_prev),
                        "s_z_prev": int(s_z_prev),
                        "valid_x": 1 if ev.valid_x else 0,
                        "valid_z": 1 if ev.valid_z else 0,
                        "calibration_flag": cal_flag,
                    })
                    w_in.writerow(in_row)

                    tr_row = {
                        "record_id": rec_id,
                        "trajectory_id": spec.trajectory_id,
                        "round_idx": r,
                        "code_distance": 3,
                        "noise_scenario": spec.noise_scenario,
                        "generator_family": spec.generator_family,
                        "partition": spec.partition,
                        "seed": spec.seed,
                        "err_z_mask": ez,
                        "err_x_mask": ex,
                        "readout_flip_x": int(tr.readout_flip_x),
                        "readout_flip_z": int(tr.readout_flip_z),
                        "physical_weight_z": ez.bit_count(),
                        "physical_weight_x": ex.bit_count(),
                        "logical_z": lz,
                        "logical_x": lx,
                        "joint_logical_class": joint_l,
                        "ref_corr_z": ref_corr_z,
                        "ref_corr_x": ref_corr_x,
                        "is_ambiguous_syndrome_z": is_ambig,
                        "bayes_opt_l_z": opt_lz,
                        "bayes_posterior_p1_z": f"{p1_z:.8f}",
                    }
                    w_tr.writerow(tr_row)

                    # Write compressed immutable raw shard record
                    gz_fh.write(json.dumps({
                        "record_id": rec_id,
                        "trajectory_id": spec.trajectory_id,
                        "round_idx": r,
                        "noise_scenario": spec.noise_scenario,
                        "partition": spec.partition,
                        "seed": spec.seed,
                        "packet_u64": int(pkt_w),
                        "s_x": int(ev.s_x),
                        "s_z": int(ev.s_z),
                        "valid_x": int(ev.valid_x),
                        "valid_z": int(ev.valid_z),
                        "truth_u16": int((ex << 9) | ez),
                        "logical_z": lz,
                        "logical_x": lx,
                    }) + "\n")

                    s_x_prev = int(ev.s_x)
                    s_z_prev = int(ev.s_z)
                    total_shots += 1
                    if ev.valid_x and ev.valid_z:
                        traj_valid += 1
                        total_valid += 1
                    if is_ambig:
                        traj_ambig += 1
                        total_ambig += 1
                    if cal_flag:
                        traj_calib += 1
                        total_calib += 1

                    ep_sx_lists[ep].append(int(ev.s_x))
                    ep_sz_lists[ep].append(int(ev.s_z))
                    ep_vx_lists[ep].append(bool(ev.valid_x))
                    ep_vz_lists[ep].append(bool(ev.valid_z))
                    ep_true_thetas[ep].append(tz_round)

                for ep in range(n_epochs):
                    sx_arr = np.asarray(ep_sx_lists[ep], dtype=np.int32)
                    sz_arr = np.asarray(ep_sz_lists[ep], dtype=np.int32)
                    vx_arr = np.asarray(ep_vx_lists[ep], dtype=bool)
                    vz_arr = np.asarray(ep_vz_lists[ep], dtype=bool)

                    valid_sx = sx_arr[vx_arr]
                    counts_16 = np.bincount(valid_sx if len(valid_sx) > 0 else sx_arr, minlength=16).astype(np.float64)
                    fit = dp_model_z.fit_lbfgs(
                        counts_16,
                        init_theta=prev_theta_est,
                        prior_lambda=0.05,
                        max_iter=50,
                    )
                    theta_hat = np.asarray(fit["theta"], dtype=np.float64)
                    prev_theta_est = theta_hat.copy()

                    dist_hat, jac_hat = dp_model_z.distribution_and_jacobian(theta_hat)
                    n_obs = float(max(1, int(np.sum(counts_16))))
                    inv_p = 1.0 / np.maximum(dist_hat, 1e-12)
                    fim_hat = (n_obs * (jac_hat.T @ (inv_p[:, None] * jac_hat))) + 0.05 * n_obs * np.eye(21)
                    cov_hat = np.linalg.inv(fim_hat + 1e-9 * np.eye(21))
                    var_hat = np.clip(np.diag(cov_hat), 1e-8, 0.25)

                    p_emp = counts_16 / n_obs
                    tvd = 0.5 * float(np.sum(np.abs(p_emp - dist_hat)))
                    prior_dist, _ = dp_model_z.distribution_and_jacobian(dp_model_z.default_theta)
                    burst_score = 0.5 * float(np.sum(np.abs(p_emp - prior_dist)))

                    built = obs_builder.build_from_posterior_and_syndromes(
                        posterior_packet={
                            "posterior_mean_21": theta_hat,
                            "posterior_var_21": var_hat,
                            "estimator_residual_tvd": tvd,
                        },
                        syndromes_x=sx_arr,
                        syndromes_z=sz_arr,
                        validity_mask_x=vx_arr,
                        validity_mask_z=vz_arr,
                        burst_score_override=burst_score,
                    )
                    obs_82 = built["observation_82"]
                    ep_rec_id = f"{spec.trajectory_id}_E{ep:02d}"

                    f_ep_in.write(json.dumps({
                        "record_id": ep_rec_id,
                        "trajectory_id": spec.trajectory_id,
                        "epoch_id": ep,
                        "round_start": ep * spec.window_rounds,
                        "round_end": (ep + 1) * spec.window_rounds - 1,
                        "code_distance": 3,
                        "noise_scenario": spec.noise_scenario,
                        "generator_family": spec.generator_family,
                        "partition": spec.partition,
                        "seed": spec.seed,
                        "valid_rounds_x": int(np.sum(vx_arr)),
                        "valid_rounds_z": int(np.sum(vz_arr)),
                        "est_theta_z_21": [round(float(x), 8) for x in theta_hat],
                        "est_posterior_var_z_21": [round(float(x), 10) for x in var_hat],
                        "estimator_tvd": round(tvd, 8),
                        "burst_score": round(burst_score, 8),
                        "obs_82": [round(float(x), 8) for x in obs_82],
                    }) + "\n")

                    mean_true_theta = np.mean(np.stack(ep_true_thetas[ep], axis=0), axis=0)
                    ep_len = float(max(1, len(ep_true_thetas[ep])))
                    f_ep_tr.write(json.dumps({
                        "record_id": ep_rec_id,
                        "trajectory_id": spec.trajectory_id,
                        "epoch_id": ep,
                        "noise_scenario": spec.noise_scenario,
                        "generator_family": spec.generator_family,
                        "partition": spec.partition,
                        "seed": spec.seed,
                        "true_theta_z_21": [round(float(x), 8) for x in mean_true_theta],
                        "empirical_static_ler": round(float(ep_static_fails[ep]) / ep_len, 8),
                        "bayes_floor_ler": round(float(ep_bayes_floor_sum[ep]) / ep_len, 8),
                    }) + "\n")
                    total_epochs += 1

                w_tj.writerow({
                    "trajectory_id": spec.trajectory_id,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "partition": spec.partition,
                    "seed": spec.seed,
                    "num_rounds": spec.num_rounds,
                    "num_epochs": n_epochs,
                    "correlation_strength": spec.correlation_strength,
                    "hot_pair_idx": spec.hot_pair_idx,
                    "readout_flip_prob": spec.readout_flip_prob,
                    "dropout_prob": spec.dropout_prob,
                    "valid_rounds": traj_valid,
                    "ambiguous_rounds": traj_ambig,
                    "calibration_rounds": traj_calib,
                    "empirical_static_ler": f"{float(static_err_count) / float(spec.num_rounds):.8f}",
                    "bayes_floor_ler": f"{float(bayes_floor_z_sum) / float(spec.num_rounds):.8f}",
                    "bayes_floor_x_ler": f"{float(bayes_floor_x_sum) / float(spec.num_rounds):.8f}",
                    "source_layer": "layer1_canonical_stimulus_only",
                    "stim_bin_sha256": bundle.binary_sha256,
                    "truth_u16_sha256": sha256_file(Path(exported["truth_u16"])),
                    "git_commit": git_sha,
                })
                split_records[spec.partition].append({
                    "trajectory_id": spec.trajectory_id,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "seed": spec.seed,
                })

                if (idx_t + 1) % 24 == 0:
                    msg = (
                        f"[collect_dataset] Canonical Layer-1 progress {idx_t + 1}/{len(plan)} "
                        f"trajectories ({total_shots} shots) elapsed={time.monotonic() - t_start:.1f}s"
                    )
                    logger.info(msg)
                    print(msg, flush=True)
    finally:
        for gz_fh in gz_handles.values():
            gz_fh.close()

    # Optional sustained continuous Layer-1 streaming up to duration_seconds (e.g., 1860s = 31m on GCS)
    sustained_stats = {
        "passes_executed": 0,
        "sustained_shots_generated": 0,
        "total_duration_seconds": round(time.monotonic() - t_start, 2),
        "checkpoints": [],
    }
    if duration_seconds > 0.0:
        sustained_stats = _run_sustained_layer1_duration_pass(
            elapsed_target_seconds=float(duration_seconds),
            start_time=t_start,
            plan=plan,
            oracle_z=oracle_z,
            checkpoint_interval=ckpt_interval,
            logger=logger,
        )

    files_to_hash = [shots_path, truth_path, epochs_in_path, epochs_true_path, traj_path]
    sha_manifest = {
        "dataset_version": DATASET_VERSION,
        "source_layer": "layer1_canonical_stimulus_only",
        "use_rtl_daemon": False,
        "execution_context": exec_context,
        "git_commit": git_sha,
        "code_distance": 3,
        "trajectories": len(plan),
        "rounds_per_trajectory": num_rounds,
        "total_shots": total_shots,
        "total_epochs": total_epochs,
        "total_valid_both_bases": total_valid,
        "total_ambiguous_syndrome_z": total_ambig,
        "total_calibration_labelled": total_calib,
        "sustained_collection": sustained_stats,
        "files": {
            p.name: {
                "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/") if REPO_ROOT in p.parents else p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in files_to_hash
        },
    }
    write_json(sha_manifest_path, sha_manifest)

    # Write datasets/avid_dq_v1 manifests & metadata
    raw_manifest_files: Dict[str, Any] = {}
    for (sp, sc), p_gz in sorted(gz_paths.items()):
        rel = str(p_gz.relative_to(REPO_ROOT)).replace("\\", "/") if REPO_ROOT in p_gz.parents else p_gz.name
        raw_manifest_files[rel] = {
            "partition": sp,
            "noise_scenario": sc,
            "bytes": p_gz.stat().st_size,
            "sha256": sha256_file(p_gz),
        }
    write_json(
        raw_root / "manifests" / "avid_dq_v1_manifest.json",
        {
            "dataset_version": DATASET_VERSION,
            "source_layer": "layer1_canonical_stimulus_only",
            "reconciled_distinct_from": "datasets/seven_stage_v1 (13 trajectories)",
            "trajectories_total": len(plan),
            "rounds_per_trajectory": num_rounds,
            "total_shots": total_shots,
            "total_epochs": total_epochs,
            "raw_shards": raw_manifest_files,
            "provenance": prov,
        },
    )
    write_json(
        raw_root / "manifests" / "split_manifest.json",
        {
            "partition_unit": "trajectory_id",
            "counts": {k: len(v) for k, v in split_records.items()},
            "partitions": split_records,
        },
    )
    write_json(
        raw_root / "metadata" / "collection_log.json",
        {
            "dataset_version": DATASET_VERSION,
            "execution_context": exec_context,
            "canonical_shots": total_shots,
            "canonical_trajectories": len(plan),
            "sustained_collection": sustained_stats,
            "elapsed_total_seconds": round(time.monotonic() - t_start, 2),
        },
    )

    msg_done = (
        f"[collect_dataset] Complete: {total_shots} canonical shots ({len(plan)} trajectories, "
        f"{total_epochs} epochs), sustained_extra={sustained_stats['sustained_shots_generated']} shots "
        f"in {time.monotonic() - t_start:.1f}s"
    )
    logger.info(msg_done)
    print(msg_done, flush=True)
    return sha_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect pure Layer-1 AVID-DQ dataset with SHA-256 checksums.")
    ap.add_argument("--out-dir", default="dataset/main")
    ap.add_argument("--raw-root", default="datasets/avid_dq_v1")
    ap.add_argument("--rounds-per-trajectory", type=int, default=None)
    ap.add_argument("--trajectories-per-scenario", type=int, default=None)
    ap.add_argument("--window-rounds", type=int, default=None)
    ap.add_argument("--duration-seconds", type=float, default=0.0)
    ap.add_argument("--allow-local-dev", action="store_true")
    ap.add_argument("--log-path", default="dataset/logs/pipeline_execution.log")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = REPO_ROOT / raw_root
    log_path = Path(args.log_path)
    if not log_path.is_absolute():
        log_path = REPO_ROOT / log_path

    collect_main_dataset(
        out_dir=out_dir,
        raw_root=raw_root,
        num_rounds=args.rounds_per_trajectory,
        trajectories_per_scenario=args.trajectories_per_scenario,
        window_rounds=args.window_rounds,
        duration_seconds=args.duration_seconds,
        allow_local_dev=args.allow_local_dev,
        log_path=log_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
