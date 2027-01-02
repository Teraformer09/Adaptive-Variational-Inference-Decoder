"""AVID V4.2 Matched Modes A-I Campaign Runner (for GCS execution).

Modes (matched on identical seeded trajectories via paired CRN):
  A: static_baseline                 (uniform p=0.01, standard_bp)
  B: syndrome_only_standard_bp       (NoiseBelief from syndrome only, standard_bp)
  C: control_only_standard_bp        (NoiseBelief from control only — zero syndrome input!)
  D: joint_standard_bp               (NoiseBelief from joint likelihood, standard_bp)
  E: oracle_offline_bound            (offline non-deployable ground-truth upper bound, standard_bp)
  F: joint_heuristic_policy          (joint NoiseBelief + fixed heuristic policy, correlated_bp)
  G: joint_r2d2_trained_policy       (joint NoiseBelief + frozen R2D2 sequence-trained policy, correlated_bp)
  H: joint_correlated_bp             (joint NoiseBelief + correlated_bp)
  I: joint_standard_bp_paired        (joint NoiseBelief + standard_bp paired head-to-head vs H)

Persists raw trajectories, summary JSON, attribution JSON, power report, profiler report,
and SHA-256 manifest under reports/v4_2/d{d}/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_belief
from avid.layer2.adaptation.decoder_weight_mapper import StructuredDecoderWeights, belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.control_feature_extractor import extract_control_sequence
from avid.layer2.estimation.noise_belief import NoiseBelief
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_belief
from avid.layer2.estimation.syndrome_feature_extractor import extract_syndrome_features_v4_2
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from avid.layer2.policy.recurrent_graph_encoder import pool_typed_graph
from avid.layer2.policy.replay_buffer import EpisodeRecord
from decoder.bp_decoder import decode_bp
from experiments.evaluation.mechanism_attribution import compute_mechanism_attribution
from experiments.evaluation.noise_regime_report import summarize_by_regime
from experiments.evaluation.performance_profiler import PerformanceProfiler
from experiments.evaluation.power_analysis import estimate_required_seeds
from experiments.evaluation.statistical_analysis import holm_bonferroni, summarize_paired_rates, tost_equivalence_test, wilson_95
from experiments.runners.run_noise_regime_experiment import run_noise_regime_episodes
from simulation.reference.code_model.code_registry import load_code_profile


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _heuristic_action(belief: NoiseBelief) -> str:
    if belief.p_burst > 0.25:
        return "a_B_burst_response"
    if belief.p_zz_pair and max(belief.p_zz_pair.values()) > 0.02:
        return "a_P_pair_emphasis"
    return "a_M_mixed_model"


def _decode_episode_structured(
    profile,
    registry: PairEdgeRegistry,
    syndrome_dict: Dict[str, object],
    logical_outcomes: List[int],
    weights: StructuredDecoderWeights,
    decoder_mode: str,
    *,
    max_iter: int = 8,
) -> Dict[str, object]:
    dx = np.asarray(syndrome_dict["dX"], dtype=np.uint8)[:, -1, :]
    dz = np.asarray(syndrome_dict["dZ"], dtype=np.uint8)[:, -1, :]
    n_shots = len(logical_outcomes)
    z_fail = x_fail = conv_x = conv_z = 0
    for i in range(n_shots):
        rx = decode_bp(profile.code.Hx, dx[i], weights, channel="Z", decoder_mode=decoder_mode, registry=registry, max_iter=max_iter)
        rz = decode_bp(profile.code.Hz, dz[i], weights, channel="X", decoder_mode=decoder_mode, registry=registry, max_iter=max_iter)
        if rx["converged"]:
            conv_x += 1
        if rz["converged"]:
            conv_z += 1
        flip_z = int(np.dot(profile.code.logical_X[0], rx["estimate"]) % 2)
        flip_x = int(np.dot(profile.code.logical_Z[0], rz["estimate"]) % 2)
        if (int(logical_outcomes[i]) ^ flip_x) != 0:
            z_fail += 1
        if flip_z != 0:
            x_fail += 1
    return {
        "n_shots": n_shots,
        "z_ler": float(z_fail / n_shots) if n_shots else 0.0,
        "x_ler": float(x_fail / n_shots) if n_shots else 0.0,
        "z_fail": z_fail,
        "x_fail": x_fail,
        "z_ler_wilson95": list(wilson_95(z_fail, n_shots)),
        "bp_converged_x_rate": float(conv_x / n_shots) if n_shots else 0.0,
        "bp_converged_z_rate": float(conv_z / n_shots) if n_shots else 0.0,
    }


def run_v4_2_campaign(
    *,
    distance: int,
    calibration_json: str,
    train_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...],
    eval_seeds: tuple[int, ...],
    rounds: int,
    shots: int,
    out_dir: Path,
) -> Dict[str, Any]:
    prof = PerformanceProfiler()
    t_start = time.perf_counter()
    profile = load_code_profile(distance)
    registry = PairEdgeRegistry.from_code_profile(profile)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_eps = run_noise_regime_episodes(distance=distance, calibration_json=calibration_json, seeds=train_seeds, rounds=rounds, shots=shots)
    val_eps = run_noise_regime_episodes(distance=distance, calibration_json=calibration_json, seeds=val_seeds, rounds=rounds, shots=shots)
    eval_eps = run_noise_regime_episodes(distance=distance, calibration_json=calibration_json, seeds=eval_seeds, rounds=rounds, shots=shots)

    # Train faithful recurrent R2D2 on train_seeds ONLY (sequence replay + burn-in + Double-Q + target sync).
    agent = R2D2GraphAgent(hidden_dim=16, lr=0.04, gamma=0.90, epsilon=0.20, n_step=1, target_update_interval=5, seed=2026)
    reg_to_id = {"R_S": 0, "R_P": 1, "R_B": 4}
    id_to_reg = {0: "R_S", 1: "R_P", 2: "R_S", 3: "R_S", 4: "R_B"}
    id_to_act = {0: "a_S_single_emphasis", 1: "a_P_pair_emphasis", 2: "a_M_mixed_model", 3: "a_H_conservative_hold", 4: "a_B_burst_response"}

    for ep in train_eps:
        obs_seq, act_seq, rew_seq, done_seq = [], [], [], []
        agent.reset_episode()
        treg = ep.truth_eval_only["true_regime"]
        tgt_id = reg_to_id[treg]
        for r in range(rounds):
            g = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=True)
            obs_seq.append(pool_typed_graph(g))
            dec = agent.select_action(g, explore=True)
            act_seq.append(dec.action_id)
            rew_seq.append(1.0 if dec.action_id == tgt_id else -0.3)
            done_seq.append(r == rounds - 1)
        agent.store_episode(
            EpisodeRecord(
                episode_id=ep.episode_id,
                seed=int(ep.provenance["master_seed"]),
                observations=np.asarray(obs_seq, dtype=np.float64),
                actions=np.asarray(act_seq, dtype=np.int64),
                rewards=np.asarray(rew_seq, dtype=np.float64),
                dones=np.asarray(done_seq, dtype=bool),
                init_hidden=agent.encoder.init_hidden(),
            )
        )

    train_losses = []
    for step_i in range(25):
        m = agent.train_on_sequences(batch_size=min(4, len(agent.seq_replay)), burn_in=1, learn_len=max(1, rounds - 1), seed=3100 + step_i)
        train_losses.append(float(m["loss"]))
    ckpt_path = out_dir / "r2d2_checkpoint.json"
    ckpt_sha = agent.save_checkpoint(ckpt_path)

    # Validate checkpoint freeze on val_seeds (no gradient updates!).
    val_correct = 0
    for ep in val_eps:
        agent.reset_episode()
        dec = None
        for r in range(rounds):
            g = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=True)
            dec = agent.select_action(g, explore=False)
        if id_to_reg[dec.action_id] == ep.truth_eval_only["true_regime"]:
            val_correct += 1
    val_acc = float(val_correct / len(val_eps)) if val_eps else 0.0

    # Static baseline structured weights
    static_belief = NoiseBelief(
        distance=distance,
        profile_hash=profile.profile_hash,
        p_x_single=np.full(profile.n_data, 0.01, dtype=np.float64),
        p_z_single=np.full(profile.n_data, 0.01, dtype=np.float64),
        p_xx_pair={},
        p_zz_pair={},
        p_xz_pair={},
        p_burst=0.0,
        temporal_rho=0.0,
        uncertainty={"std_single": 0.0, "std_pair": 0.0},
        round_index=0,
        confidence=1.0,
        validity={"syndrome": False, "control": False},
    )
    w_static = belief_to_decoder_weights(static_belief, registry, decoder_mode="standard_bp")

    mode_names = [
        "A_static",
        "B_syndrome_only",
        "C_control_only",
        "D_joint_std",
        "E_oracle",
        "F_heuristic_corr",
        "G_r2d2_corr",
        "H_joint_corr",
        "I_joint_std_paired",
    ]
    z_lers: Dict[str, List[float]] = {m: [] for m in mode_names}
    x_lers: Dict[str, List[float]] = {m: [] for m in mode_names}
    true_regs: List[str] = []
    attr_preds: Dict[str, List[str]] = {"B_syndrome_only": [], "C_control_only": [], "D_joint": [], "G_r2d2": []}
    traj_rows: List[Dict[str, Any]] = []

    sb_b = ShadowBankManager(w_static.z_llr_q7_8, initial_structured=w_static)
    sb_c = ShadowBankManager(w_static.z_llr_q7_8, initial_structured=w_static)
    sb_d = ShadowBankManager(w_static.z_llr_q7_8, initial_structured=w_static)
    sb_h = ShadowBankManager(w_static.z_llr_q7_8, initial_structured=w_static)

    for ep in eval_eps:
        treg = ep.truth_eval_only["true_regime"]
        true_regs.append(treg)
        l_out = ep.truth_eval_only["logical_outcomes"]

        with prof.measure("feature_extraction"):
            sf = extract_syndrome_features_v4_2(ep.syndrome_inference_dict)
            cf_seq = extract_control_sequence(ep.control_summary_by_round, rounds)
            cf_last = cf_seq[-1]

        with prof.measure("estimator_B_C_D"):
            b_syn, d_syn = estimate_noise_belief(profile, registry, syndrome_features=sf, mode="syndrome_only", round_index=rounds - 1, n_shots=shots)
            b_ctrl, d_ctrl = estimate_noise_belief(profile, registry, control_features=cf_last, mode="control_only", round_index=rounds - 1, n_shots=shots)
            b_jnt, d_jnt = estimate_noise_belief(profile, registry, syndrome_features=sf, control_features=cf_last, mode="joint", round_index=rounds - 1, n_shots=shots)

        with prof.measure("r2d2_inference"):
            agent.reset_episode()
            dec_r2 = None
            for r in range(rounds):
                g = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=True)
                dec_r2 = agent.select_action(g, explore=False)

        attr_preds["B_syndrome_only"].append(str(d_syn["predicted_regime"]))
        attr_preds["C_control_only"].append(str(d_ctrl["predicted_regime"]))
        attr_preds["D_joint"].append(str(d_jnt["predicted_regime"]))
        attr_preds["G_r2d2"].append(id_to_reg[dec_r2.action_id])

        with prof.measure("shadow_commit"):
            _, w_b, _ = propose_and_commit_belief(b_syn, registry, sb_b, decoder_mode="standard_bp", min_confidence=0.1)
            _, w_c, _ = propose_and_commit_belief(b_ctrl, registry, sb_c, decoder_mode="standard_bp", min_confidence=0.1)
            _, w_d, _ = propose_and_commit_belief(b_jnt, registry, sb_d, decoder_mode="standard_bp", min_confidence=0.1)
            _, w_h, _ = propose_and_commit_belief(b_jnt, registry, sb_h, decoder_mode="correlated_bp", min_confidence=0.1)

        # Heuristic (F) and R2D2 (G) modulate decoder mode / hold policy on joint belief
        w_f = belief_to_decoder_weights(b_jnt, registry, decoder_mode="correlated_bp" if _heuristic_action(b_jnt) == "a_P_pair_emphasis" else "standard_bp")
        f_mode = w_f.decoder_mode
        g_act = id_to_act[dec_r2.action_id]
        w_g = w_static if g_act == "a_H_conservative_hold" else belief_to_decoder_weights(b_jnt, registry, decoder_mode="correlated_bp")
        g_mode = "standard_bp" if g_act == "a_H_conservative_hold" else "correlated_bp"

        # Offline oracle upper bound (NEVER deployable online)
        tp = float(np.clip(0.005 * ep.truth_eval_only["true_params"]["gate_scale"] + ep.pulse_mean_infidelity, 1e-4, 0.45))
        b_or = NoiseBelief(
            distance=distance,
            profile_hash=profile.profile_hash,
            p_x_single=np.full(profile.n_data, tp),
            p_z_single=np.full(profile.n_data, tp),
            p_xx_pair={},
            p_zz_pair={p: min(0.4, ep.pulse_mean_infidelity * 0.5) for p in registry.pairs} if ep.pulse_mean_infidelity > 0 else {},
            p_xz_pair={},
            p_burst=1.0 if treg == "R_B" else 0.0,
            temporal_rho=0.0,
            uncertainty={"oracle": 0.0},
            round_index=rounds - 1,
            confidence=1.0,
            validity={"oracle": True},
            streams_used=("oracle_eval_only",),
        )
        w_e = belief_to_decoder_weights(b_or, registry, decoder_mode="correlated_bp")

        mode_cfgs = {
            "A_static": (w_static, "standard_bp"),
            "B_syndrome_only": (w_b, "standard_bp"),
            "C_control_only": (w_c, "standard_bp"),
            "D_joint_std": (w_d, "standard_bp"),
            "E_oracle": (w_e, "correlated_bp"),
            "F_heuristic_corr": (w_f, f_mode),
            "G_r2d2_corr": (w_g, g_mode),
            "H_joint_corr": (w_h, "correlated_bp"),
            "I_joint_std_paired": (w_d, "standard_bp"),
        }

        row: Dict[str, Any] = {
            "episode_id": ep.episode_id,
            "master_seed": int(ep.provenance["master_seed"]),
            "distance": distance,
            "true_regime": treg,
            "pulse_mean_infidelity": ep.pulse_mean_infidelity,
            "preds": {k: v[-1] for k, v in attr_preds.items()},
            "belief_D_hash": b_jnt.content_hash(),
            "weights_H_checksum": w_h.checksum,
            "modes": {},
        }
        with prof.measure("decode_all_9_modes"):
            for mname, (mw, dmode) in mode_cfgs.items():
                ev = _decode_episode_structured(profile, registry, ep.syndrome_inference_dict, l_out, mw, dmode)
                z_lers[mname].append(float(ev["z_ler"]))
                x_lers[mname].append(float(ev["x_ler"]))
                row["modes"][mname] = ev
        traj_rows.append(row)

    traj_path = out_dir / "trajectories.jsonl"
    traj_path.write_text("\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8")

    # Seed-level paired statistical comparisons + Holm-Bonferroni + TOST equivalence
    seed_z: Dict[str, List[float]] = {m: [] for m in mode_names}
    for sd in eval_seeds:
        sub = [r for r in traj_rows if r["master_seed"] == sd]
        for m in mode_names:
            seed_z[m].append(float(np.mean([r["modes"][m]["z_ler"] for r in sub])))

    comps = {
        "H_minus_A": summarize_paired_rates(seed_z["A_static"], seed_z["H_joint_corr"], seed=5001),
        "H_minus_I": summarize_paired_rates(seed_z["I_joint_std_paired"], seed_z["H_joint_corr"], seed=5002),
        "D_minus_B": summarize_paired_rates(seed_z["B_syndrome_only"], seed_z["D_joint_std"], seed=5003),
        "G_minus_F": summarize_paired_rates(seed_z["F_heuristic_corr"], seed_z["G_r2d2_corr"], seed=5004),
        "E_minus_A": summarize_paired_rates(seed_z["A_static"], seed_z["E_oracle"], seed=5005),
    }
    ckeys = list(comps.keys())
    adj_p = holm_bonferroni([comps[k]["paired_t_pvalue"] for k in ckeys])
    for i, k in enumerate(ckeys):
        comps[k]["paired_t_pvalue_holm"] = adj_p[i]
    equiv_H_vs_I = tost_equivalence_test(seed_z["I_joint_std_paired"], seed_z["H_joint_corr"], margin=0.02)

    attribution = {k: compute_mechanism_attribution(true_regs, v) for k, v in attr_preds.items()}
    attr_path = out_dir / "attribution.json"
    attr_path.write_text(json.dumps({"distance": distance, "attribution": attribution}, indent=2) + "\n", encoding="utf-8")

    # Compute power estimate from observed D vs B paired std
    power_est = estimate_required_seeds(target_effect=0.02, paired_std=max(comps["H_minus_A"]["std_diff"], 0.01), n_comparisons=len(ckeys))

    summary: Dict[str, Any] = {
        "schema_version": "v4.2.0",
        "distance": distance,
        "execution_class": "hardware-informed simulation (no IBM Runtime)",
        "hardware_scope_note": "d=5 is software-only (no d=5 FPGA RTL claim)" if distance == 5 else "d=3 software simulation (FPGA RTL unchanged)",
        "source_commit": _git_sha(),
        "code_profile_hash": profile.profile_hash,
        "registry_hash": registry.registry_hash,
        "calibration_json": calibration_json,
        "calibration_sha256": _sha256_file(Path(calibration_json)),
        "r2d2_checkpoint_sha256": ckpt_sha,
        "r2d2_train_loss_first": train_losses[0],
        "r2d2_train_loss_last": train_losses[-1],
        "r2d2_val_acc": val_acc,
        "train_seeds": list(train_seeds),
        "val_seeds": list(val_seeds),
        "eval_seeds": list(eval_seeds),
        "n_eval_independent_seeds": len(eval_seeds),
        "n_eval_episodes": len(eval_eps),
        "rounds": rounds,
        "shots_per_episode": shots,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "z_ler_means": {m: float(np.mean(v)) for m, v in z_lers.items()},
        "x_ler_means": {m: float(np.mean(v)) for m, v in x_lers.items()},
        "by_regime": summarize_by_regime(traj_rows, mode_names),
        "paired_seed_comparisons_z_ler": comps,
        "equivalence_H_vs_I_margin_0_02": equiv_H_vs_I,
        "power_analysis": power_est,
        "profiler": prof.summary(),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0], "cpus": os.cpu_count()},
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "v4.2.0",
        "distance": distance,
        "source_commit": summary["source_commit"],
        "artifacts": {
            str(traj_path): _sha256_file(traj_path),
            str(sum_path): _sha256_file(sum_path),
            str(attr_path): _sha256_file(attr_path),
            str(ckpt_path): ckpt_sha,
        },
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AVID V4.2 matched Modes A-I campaign.")
    parser.add_argument("--distance", type=int, choices=(3, 5), required=True)
    parser.add_argument("--n-train-seeds", type=int, default=4)
    parser.add_argument("--n-val-seeds", type=int, default=2)
    parser.add_argument("--n-eval-seeds", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    cal = (
        "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
        if args.distance == 3
        else "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"
    )
    out = Path(args.out_dir or f"reports/v4_2/d{args.distance}")
    s = run_v4_2_campaign(
        distance=args.distance,
        calibration_json=cal,
        train_seeds=tuple(2026 + i for i in range(args.n_train_seeds)),
        val_seeds=tuple(3026 + i for i in range(args.n_val_seeds)),
        eval_seeds=tuple(4026 + i for i in range(args.n_eval_seeds)),
        rounds=args.rounds,
        shots=args.shots,
        out_dir=out,
    )
    print(
        f"[DONE V4.2] d={args.distance} n_seeds={s['n_eval_independent_seeds']} elapsed={s['elapsed_seconds']}s | "
        f"Z-LER A={s['z_ler_means']['A_static']:.4f} B={s['z_ler_means']['B_syndrome_only']:.4f} "
        f"C={s['z_ler_means']['C_control_only']:.4f} D={s['z_ler_means']['D_joint_std']:.4f} "
        f"E={s['z_ler_means']['E_oracle']:.4f} H(corr)={s['z_ler_means']['H_joint_corr']:.4f} "
        f"G(r2d2)={s['z_ler_means']['G_r2d2_corr']:.4f} | "
        f"r2d2_loss={s['r2d2_train_loss_first']:.3f}->{s['r2d2_train_loss_last']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
