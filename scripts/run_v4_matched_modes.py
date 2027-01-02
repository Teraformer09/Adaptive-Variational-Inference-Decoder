"""AVID V4.1 Matched Modes A-E Experiment Runner (for GCS execution).

Modes (evaluated on IDENTICAL seeded trajectories using paired CRN):
  A: static_baseline          (fixed uniform Q7.8 weight p=0.01)
  B: syndrome_only            (estimator + R2D2 graph agent, enable_control=False)
  C: control_only             (estimator conditioned on control features, masked syndrome)
  D: joint_control_syndrome   (estimator + R2D2 graph agent, enable_control=True)
  E: oracle_offline_bound     (offline non-deployable upper bound using true latent rates)

Persists raw per-trajectory JSONL before aggregation, paired statistical tests with
bootstrap 95% CIs and Holm-Bonferroni adjusted p-values, and a SHA-256 manifest.
All results are hardware-informed simulation only (no IBM Runtime, d=5 software-only).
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

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import AlignedRoundObservation, align_episode_observations
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from experiments.evaluation.mechanism_attribution import compute_mechanism_attribution
from experiments.evaluation.statistical_analysis import holm_bonferroni, summarize_paired_rates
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


def _mask_syndrome(obs: AlignedRoundObservation) -> AlignedRoundObservation:
    """Create a control-only observation with syndrome features masked to neutral 0.0."""
    return AlignedRoundObservation(
        round_index=obs.round_index,
        syndrome_features=np.zeros_like(obs.syndrome_features),
        control_features=obs.control_features.copy(),
        control_valid=obs.control_valid,
        used_mode="control_only_masked_syndrome",
    )


def run_matched_modes(
    *,
    distance: int,
    calibration_json: str,
    train_seeds: tuple[int, ...],
    eval_seeds: tuple[int, ...],
    rounds: int,
    shots: int,
    out_dir: Path,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    profile = load_code_profile(distance)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_eps = run_noise_regime_episodes(
        distance=distance, calibration_json=calibration_json, seeds=train_seeds, rounds=rounds, shots=shots
    )
    eval_eps = run_noise_regime_episodes(
        distance=distance, calibration_json=calibration_json, seeds=eval_seeds, rounds=rounds, shots=shots
    )

    # Train R2D2 graph agents strictly on train_seeds (separate from eval_seeds).
    r2_syn = R2D2GraphAgent(seed=2026)
    r2_ctrl = R2D2GraphAgent(seed=2026)
    id_to_reg = {0: "R_S", 1: "R_P", 2: "R_S", 3: "R_S", 4: "R_B"}
    reg_to_id = {"R_S": 0, "R_P": 1, "R_B": 4}
    id_to_action = {
        0: "a_S_single_emphasis",
        1: "a_P_pair_emphasis",
        2: "a_M_mixed_model",
        3: "a_H_conservative_hold",
        4: "a_B_burst_response",
    }
    for _ in range(6):
        for ep in train_eps:
            treg = ep.truth_eval_only["true_regime"]
            target_id = reg_to_id[treg]
            for agent, use_c in ((r2_syn, False), (r2_ctrl, True)):
                agent.reset_episode()
                for r in range(rounds):
                    h_prev = agent.h.copy()
                    g = build_graph_observation(
                        profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=use_c
                    )
                    dec = agent.select_action(g, explore=True)
                    rew = 1.0 if dec.action_id == target_id else -0.4
                    agent.update(h_prev, dec.action_id, rew, agent.h, done=(r == rounds - 1))

    w_static = probs_to_q7_8_vector(np.full(profile.n_data, 0.01))
    sb_syn = ShadowBankManager(w_static)
    sb_ctrl_only = ShadowBankManager(w_static)
    sb_joint = ShadowBankManager(w_static)

    traj_rows: List[Dict[str, Any]] = []
    true_regs: List[str] = []
    preds = {"B_syndrome_only": [], "C_control_only": [], "D_joint": [], "B_r2d2": [], "D_r2d2": []}
    z_lers: Dict[str, List[float]] = {k: [] for k in ("A_static", "B_syndrome_only", "C_control_only", "D_joint", "E_oracle")}
    x_lers: Dict[str, List[float]] = {k: [] for k in ("A_static", "B_syndrome_only", "C_control_only", "D_joint", "E_oracle")}

    for ep in eval_eps:
        treg = ep.truth_eval_only["true_regime"]
        true_regs.append(treg)
        l_out = ep.truth_eval_only["logical_outcomes"]

        al_syn = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=False)
        al_joint = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
        obs_c_only = _mask_syndrome(al_joint[-1])

        # R2D2 policy action selection (no ground truth).
        r2_syn.reset_episode()
        r2_ctrl.reset_episode()
        dec_syn = dec_ctrl = None
        for r in range(rounds):
            g_s = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=False)
            g_j = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=True)
            dec_syn = r2_syn.select_action(g_s, explore=False)
            dec_ctrl = r2_ctrl.select_action(g_j, explore=False)

        act_b = id_to_action[dec_syn.action_id]
        act_d = id_to_action[dec_ctrl.action_id]
        preds["B_r2d2"].append(id_to_reg[dec_syn.action_id])
        preds["D_r2d2"].append(id_to_reg[dec_ctrl.action_id])

        est_b = estimate_noise_parameters(al_syn[-1], action_mode=act_b)
        est_c = estimate_noise_parameters(obs_c_only, action_mode="a_M_mixed_model")
        est_d = estimate_noise_parameters(al_joint[-1], action_mode=act_d)
        preds["B_syndrome_only"].append(est_b.predicted_regime)
        preds["C_control_only"].append(est_c.predicted_regime)
        preds["D_joint"].append(est_d.predicted_regime)

        _, w_b = propose_and_commit_weights(est_b, sb_syn, profile.n_data, confidence=0.8, action_mode=act_b)
        _, w_c = propose_and_commit_weights(est_c, sb_ctrl_only, profile.n_data, confidence=0.8, action_mode="a_M_mixed_model")
        _, w_d = propose_and_commit_weights(est_d, sb_joint, profile.n_data, confidence=0.8, action_mode=act_d)

        # Offline oracle upper bound (NEVER deployable online; uses hidden simulator ground truth).
        true_p = float(np.clip(0.005 * ep.truth_eval_only["true_params"]["gate_scale"] + ep.pulse_mean_infidelity, 1.0e-4, 0.45))
        w_e = probs_to_q7_8_vector(np.full(profile.n_data, true_p))

        mode_weights = {
            "A_static": w_static,
            "B_syndrome_only": w_b,
            "C_control_only": w_c,
            "D_joint": w_d,
            "E_oracle": w_e,
        }
        row: Dict[str, Any] = {
            "episode_id": ep.episode_id,
            "distance": distance,
            "master_seed": ep.provenance["master_seed"],
            "true_regime": treg,
            "shots": shots,
            "rounds": rounds,
            "pulse_mean_infidelity": ep.pulse_mean_infidelity,
            "pred_est_B": est_b.predicted_regime,
            "pred_est_C": est_c.predicted_regime,
            "pred_est_D": est_d.predicted_regime,
            "pred_r2d2_B": id_to_reg[dec_syn.action_id],
            "pred_r2d2_D": id_to_reg[dec_ctrl.action_id],
            "modes": {},
        }
        for mname, mw in mode_weights.items():
            ev = evaluate_decoded_episode(profile, ep.syndrome_inference_dict, l_out, mw)
            z_lers[mname].append(float(ev["z_ler"]))
            x_lers[mname].append(float(ev["x_ler"]))
            row["modes"][mname] = {
                "z_ler": ev["z_ler"],
                "x_ler": ev["x_ler"],
                "z_ler_wilson95": ev["z_ler_wilson95"],
                "bp_converged_x_rate": ev["bp_converged_x_rate"],
            }
        traj_rows.append(row)

    # Save raw per-trajectory JSONL first.
    traj_path = out_dir / f"trajectories_d{distance}.jsonl"
    traj_path.write_text("\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8")

    # Paired comparisons on independent seed-level means (3 regimes averaged per seed).
    seed_means: Dict[str, List[float]] = {k: [] for k in z_lers}
    for sd in eval_seeds:
        sub = [r for r in traj_rows if r["master_seed"] == sd]
        for k in z_lers:
            seed_means[k].append(float(np.mean([r["modes"][k]["z_ler"] for r in sub])))

    raw_comps = {
        "D_minus_A": summarize_paired_rates(seed_means["A_static"], seed_means["D_joint"], seed=4001),
        "D_minus_B": summarize_paired_rates(seed_means["B_syndrome_only"], seed_means["D_joint"], seed=4002),
        "D_minus_C": summarize_paired_rates(seed_means["C_control_only"], seed_means["D_joint"], seed=4003),
        "B_minus_A": summarize_paired_rates(seed_means["A_static"], seed_means["B_syndrome_only"], seed=4004),
        "E_minus_A": summarize_paired_rates(seed_means["A_static"], seed_means["E_oracle"], seed=4005),
        "E_minus_D": summarize_paired_rates(seed_means["D_joint"], seed_means["E_oracle"], seed=4006),
    }
    comp_keys = list(raw_comps.keys())
    adj_t = holm_bonferroni([raw_comps[k]["paired_t_pvalue"] for k in comp_keys])
    adj_w = holm_bonferroni([raw_comps[k]["wilcoxon_pvalue"] for k in comp_keys])
    for i, k in enumerate(comp_keys):
        raw_comps[k]["paired_t_pvalue_holm"] = adj_t[i]
        raw_comps[k]["wilcoxon_pvalue_holm"] = adj_w[i]

    summary: Dict[str, Any] = {
        "schema_version": "v4.1.0",
        "distance": distance,
        "execution_class": "hardware-informed simulation (no IBM Runtime)",
        "hardware_scope_note": "d=5 is software-only (no d=5 FPGA RTL claim)" if distance == 5 else "d=3 software simulation (FPGA RTL unchanged)",
        "source_commit": _git_sha(),
        "code_profile_hash": profile.profile_hash,
        "calibration_json": calibration_json,
        "calibration_sha256": _sha256_file(Path(calibration_json)),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpus": os.cpu_count(),
        },
        "train_seeds": list(train_seeds),
        "eval_seeds": list(eval_seeds),
        "n_eval_independent_seeds": len(eval_seeds),
        "n_eval_episodes": len(eval_eps),
        "rounds": rounds,
        "shots_per_episode": shots,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "z_ler_means": {k: float(np.mean(v)) for k, v in z_lers.items()},
        "x_ler_means": {k: float(np.mean(v)) for k, v in x_lers.items()},
        "mechanism_attribution": {k: compute_mechanism_attribution(true_regs, v) for k, v in preds.items()},
        "paired_seed_comparisons_z_ler": raw_comps,
        "underpowered_warning": len(eval_seeds) < 20,
    }

    sum_path = out_dir / f"summary_d{distance}.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "v4.1.0",
        "distance": distance,
        "source_commit": summary["source_commit"],
        "artifacts": {
            str(traj_path): _sha256_file(traj_path),
            str(sum_path): _sha256_file(sum_path),
        },
    }
    man_path = out_dir / f"manifest_d{distance}.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AVID V4.1 matched Modes A-E evaluation.")
    parser.add_argument("--distance", type=int, choices=(3, 5), required=True)
    parser.add_argument("--n-train-seeds", type=int, default=4)
    parser.add_argument("--n-eval-seeds", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="reports/v4/v4_1_matched")
    args = parser.parse_args(argv)

    cal = (
        "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
        if args.distance == 3
        else "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"
    )
    train_seeds = tuple(2026 + i for i in range(args.n_train_seeds))
    eval_seeds = tuple(4026 + i for i in range(args.n_eval_seeds))
    s = run_matched_modes(
        distance=args.distance,
        calibration_json=cal,
        train_seeds=train_seeds,
        eval_seeds=eval_seeds,
        rounds=args.rounds,
        shots=args.shots,
        out_dir=Path(args.out_dir),
    )
    print(
        f"[DONE] d={args.distance} n_seeds={s['n_eval_independent_seeds']} elapsed={s['elapsed_seconds']}s | "
        f"Z-LER A={s['z_ler_means']['A_static']:.4f} B={s['z_ler_means']['B_syndrome_only']:.4f} "
        f"C={s['z_ler_means']['C_control_only']:.4f} D={s['z_ler_means']['D_joint']:.4f} "
        f"E={s['z_ler_means']['E_oracle']:.4f} | "
        f"attr(est B/C/D)={s['mechanism_attribution']['B_syndrome_only']['accuracy']:.3f}/"
        f"{s['mechanism_attribution']['C_control_only']['accuracy']:.3f}/"
        f"{s['mechanism_attribution']['D_joint']['accuracy']:.3f} | "
        f"attr(r2d2 B/D)={s['mechanism_attribution']['B_r2d2']['accuracy']:.3f}/"
        f"{s['mechanism_attribution']['D_r2d2']['accuracy']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
