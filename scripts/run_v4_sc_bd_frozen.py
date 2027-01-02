#!/usr/bin/env python3
"""AVID V4 Frozen Baseline Runner: Default R2D2-SC + Integrated Mode B / Mode D / Gated B/D.

Runs N = 100 matched independent master seeds (30 original V3 Table 3 seeds
124815..124844 + 70 new seeds 200001..200070) across all 10 scenarios:
  - 6 original V3 scenarios (stationary, correlated, heldout_multi_pair,
    alias_single_hot_matched, heldout_alias_single_08, slowly_drifting_noise)
  - 4 V4.3 extended scenarios (zz_crosstalk, xx_crosstalk, xz_crosstalk, spectator_burst_mixed)

Compares:
  - V3_static
  - V3_mode_B (project_pairs=False)
  - V3_mode_D (project_pairs=True)
  - V4_SC_mode_B (R2D2-SC default + Mode B)
  - V4_SC_mode_D (R2D2-SC default + Mode D)
  - V4_SC_gated_BD (R2D2-SC default gating between Mode B and Mode D)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.v3_pair_projection import apply_sc_integrated_bd
from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2
from avid.layer2.observation.multimodal_observation import DEFAULT_OBSERVATION_MODE, build_multimodal_observation
from avid.layer2.policy.multimodal_r2d2 import MultimodalR2D2Agent
from decoder.bp_decoder import decode_min_sum_bp
from simulation.reference.code_model.code_registry import load_code_profile

# Import canonical scenario definitions & generator from V3 vs V4.3 benchmark
from scripts.run_v3_vs_v4_3_benchmark import ALL_100_SEEDS, SCENARIOS, _bootstrap_ci, _generate_trajectory, _holm, _score_decoder, _sha256
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="reports/v4_sc_bd_frozen")
    parser.add_argument("--shots", type=int, default=128)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    for sub in ("data", "figures", "manifests"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert DEFAULT_OBSERVATION_MODE == "SC", f"Expected default SC, got {DEFAULT_OBSERVATION_MODE}"

    profile = load_code_profile(3)
    registry = PairEdgeRegistry.from_code_profile(profile)
    rounds = 3
    shots = int(args.shots)

    # Load frozen R2D2-SC checkpoint (default V4 policy)
    agent = MultimodalR2D2Agent()
    assert agent.mode == "SC"
    ckpt_path = Path("reports/v4_3/d3/r2d2_SC_checkpoint.json")
    agent.load_checkpoint(ckpt_path)
    ckpt_sha = _sha256(ckpt_path)

    w_static_z = probs_to_q7_8_vector(np.full(9, 0.015))
    w_static_x = probs_to_q7_8_vector(np.full(9, 0.012))

    methods = ["V3_static", "V3_mode_B", "V3_mode_D", "V4_SC_mode_B", "V4_SC_mode_D", "V4_SC_gated_BD"]
    agg: Dict[str, Dict[str, List[float]]] = {sc["name"]: {m: [] for m in methods} for sc in SCENARIOS}
    edits_map: Dict[str, Dict[str, List[int]]] = {sc["name"]: {m: [] for m in ("V4_SC_mode_B", "V4_SC_mode_D", "V4_SC_gated_BD")} for sc in SCENARIOS}
    gate_mode_d_rate: Dict[str, List[int]] = {sc["name"]: [] for sc in SCENARIOS}
    fp_map: Dict[str, Dict[str, List[float]]] = {sc["name"]: {m: [] for m in ("V3_mode_D", "V4_SC_mode_D", "V4_SC_gated_BD")} for sc in SCENARIOS}
    traj_rows: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for sc in SCENARIOS:
        sn = sc["name"]
        for seed in ALL_100_SEEDS:
            syn_dict, ez, ex = _generate_trajectory(profile, sc, seed=seed, shots=shots, rounds=rounds)
            dx_last = syn_dict["dX"][:, -1, :]
            dz_last = syn_dict["dZ"][:, -1, :]

            # Control telemetry for default R2D2-SC (zero ground-truth labels!)
            cf = extract_control_features_v4_2({
                "n_ops": 32, "n_2q_ops": 16,
                "n_overlapping_ops": int(32 * sc["ov_frac"]),
                "mean_duration_s": 5.2e-7,
                "mean_delivered_cmd_ratio": 1.0 + (0.06 if sc["zz_hz"] > 0 else 0.005),
                "zz_est_hz": sc["zz_hz"],
                "spectator_exposure": sc["spec_exp"],
            })
            agent.reset_episode()
            aid = 0
            prev_d = 0.0
            for r in range(rounds):
                mo = build_multimodal_observation(profile, registry, syn_dict, round_index=r, control_features=cf, prev_syndrome_density=prev_d)
                prev_d = float(mo.syndrome_features[4])
                aid, _, _ = agent.select_action(mo, explore=False)

            # Static
            pz_s = np.array([decode_min_sum_bp(profile.code.Hx, dx_last[i], w_static_z, max_iter=5)[0] for i in range(shots)], dtype=np.uint8)
            px_s = np.array([decode_min_sum_bp(profile.code.Hz, dz_last[i], w_static_x, max_iter=5)[0] for i in range(shots)], dtype=np.uint8)
            _, _, tl_s = _score_decoder(profile, ez, ex, pz_s, px_s)
            agg[sn]["V3_static"].append(tl_s)

            # Mode B, Mode D, and SC-gated B/D (all using the exact integrated v3_pair_projection module!)
            rb = apply_sc_integrated_bd(profile, dx_last, dz_last, sc_action_id=aid, project_pairs_override=False)
            rd = apply_sc_integrated_bd(profile, dx_last, dz_last, sc_action_id=aid, project_pairs_override=True)
            rg = apply_sc_integrated_bd(profile, dx_last, dz_last, sc_action_id=aid, project_pairs_override=None)

            def _eval_w(res_w):
                pz = np.array([decode_min_sum_bp(profile.code.Hx, dx_last[i], res_w.z_llr_q7_8, max_iter=5)[0] for i in range(shots)], dtype=np.uint8)
                px = np.array([decode_min_sum_bp(profile.code.Hz, dz_last[i], res_w.x_llr_q7_8, max_iter=5)[0] for i in range(shots)], dtype=np.uint8)
                return _score_decoder(profile, ez, ex, pz, px)

            _, _, tl_b = _eval_w(rb)
            _, _, tl_d = _eval_w(rd)
            _, _, tl_g = _eval_w(rg)

            agg[sn]["V3_mode_B"].append(tl_b)
            agg[sn]["V3_mode_D"].append(tl_d)
            agg[sn]["V4_SC_mode_B"].append(tl_b)
            agg[sn]["V4_SC_mode_D"].append(tl_d)
            agg[sn]["V4_SC_gated_BD"].append(tl_g)

            edits_map[sn]["V4_SC_mode_B"].append(rb.pair_projection_edits)
            edits_map[sn]["V4_SC_mode_D"].append(rd.pair_projection_edits)
            edits_map[sn]["V4_SC_gated_BD"].append(rg.pair_projection_edits)
            gate_mode_d_rate[sn].append(int(rg.project_pairs_used))

            is_nonpair = sc["true_mech"] in ("alias", "single")
            fp_map[sn]["V3_mode_D"].append(float(rd.pair_projection_edits > 0 and is_nonpair))
            fp_map[sn]["V4_SC_mode_D"].append(float(rd.pair_projection_edits > 0 and is_nonpair))
            fp_map[sn]["V4_SC_gated_BD"].append(float(rg.pair_projection_edits > 0 and is_nonpair))

            traj_rows.append({
                "scenario": sn, "seed": seed, "sc_action_id": aid, "gated_mode": rg.selected_mode,
                "static_ler": tl_s, "mode_b_ler": tl_b, "mode_d_ler": tl_d, "gated_bd_ler": tl_g,
                "edits_b": rb.pair_projection_edits, "edits_d": rd.pair_projection_edits, "edits_g": rg.pair_projection_edits,
            })

    traj_p = out_root / "data" / "trajectories_100seeds.jsonl"
    traj_p.write_text("\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8")

    # Summary CSV + Holm-Bonferroni stats (V4_SC_gated_BD vs V3_mode_D and vs V4_SC_mode_B)
    csv_rows, raw_ps, p_keys = [], [], []
    stats_out: Dict[str, Any] = {}
    for sc in SCENARIOS:
        sn = sc["name"]
        arr_st = np.array(agg[sn]["V3_static"])
        arr_b = np.array(agg[sn]["V4_SC_mode_B"])
        arr_d = np.array(agg[sn]["V4_SC_mode_D"])
        arr_g = np.array(agg[sn]["V4_SC_gated_BD"])
        diff_g_d = arr_g - arr_d
        ci_lo, ci_hi = _bootstrap_ci(diff_g_d)
        try:
            _, wp = stats.wilcoxon(diff_g_d)
            wp = float(wp)
        except ValueError:
            wp = 1.0
        raw_ps.append(wp); p_keys.append(sn)
        rel_g_d = 100.0 * (float(arr_d.mean()) - float(arr_g.mean())) / max(float(arr_d.mean()), 1e-9)
        csv_rows.append({
            "scenario": sn, "group": sc["group"], "n_seeds": len(ALL_100_SEEDS),
            "static_ler": round(float(arr_st.mean()), 5),
            "mode_b_ler": round(float(arr_b.mean()), 5),
            "mode_d_ler": round(float(arr_d.mean()), 5),
            "sc_gated_bd_ler": round(float(arr_g.mean()), 5),
            "pct_chose_mode_d": round(100.0 * float(np.mean(gate_mode_d_rate[sn])), 1),
            "edits_b": round(float(np.mean(edits_map[sn]["V4_SC_mode_B"])), 2),
            "edits_d": round(float(np.mean(edits_map[sn]["V4_SC_mode_D"])), 2),
            "edits_gated": round(float(np.mean(edits_map[sn]["V4_SC_gated_BD"])), 2),
            "fp_mode_d": round(float(np.mean(fp_map[sn]["V3_mode_D"])), 3),
            "fp_gated_bd": round(float(np.mean(fp_map[sn]["V4_SC_gated_BD"])), 3),
            "delta_gated_minus_d": round(float(diff_g_d.mean()), 5),
            "rel_imp_pct": round(rel_g_d, 2),
            "ci95_lo": round(ci_lo, 5), "ci95_hi": round(ci_hi, 5),
            "wilcoxon_p_raw": f"{wp:.3e}",
        })
        stats_out[sn] = {"delta_gated_minus_d": float(diff_g_d.mean()), "rel_imp_pct": rel_g_d, "ci95": [ci_lo, ci_hi], "wilcoxon_p_raw": wp}

    holm = _holm(raw_ps)
    for i, k in enumerate(p_keys):
        csv_rows[i]["wilcoxon_p_holm"] = f"{holm[i]:.3e}"
        stats_out[k]["wilcoxon_p_holm"] = holm[i]

    csv_p = out_root / "data" / "frozen_sc_bd_summary.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)

    (out_root / "data" / "summary.json").write_text(json.dumps({
        "schema_version": "v4.4-frozen-sc-bd",
        "commit": commit_sha,
        "default_observation_mode": DEFAULT_OBSERVATION_MODE,
        "r2d2_sc_checkpoint_sha256": ckpt_sha,
        "n_seeds": len(ALL_100_SEEDS),
        "shots_per_seed": shots,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0], "cpus": os.cpu_count()},
        "stats": stats_out,
    }, indent=2) + "\n", encoding="utf-8")

    # Figure
    names = [r["scenario"] for r in csv_rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bw = 0.20
    ax.bar(x - 1.5 * bw, [r["static_ler"] * 100 for r in csv_rows], bw, label="Static")
    ax.bar(x - 0.5 * bw, [r["mode_b_ler"] * 100 for r in csv_rows], bw, label="V4 SC + Mode B (proj=off)")
    ax.bar(x + 0.5 * bw, [r["mode_d_ler"] * 100 for r in csv_rows], bw, label="V4 SC + Mode D (proj=on)")
    ax.bar(x + 1.5 * bw, [r["sc_gated_bd_ler"] * 100 for r in csv_rows], bw, label="V4 SC Gated B/D")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=26, ha="right", fontsize=8)
    ax.set_ylabel("Total Logical Error Rate (%)")
    ax.set_title("AVID V4 Frozen Baseline: Default R2D2-SC + Mode B / D / Gated B/D (N=100 Seeds)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "fig_v4_sc_bd_frozen_comparison.png", dpi=180)
    plt.close(fig)

    # Markdown report
    lines = [
        "# AVID V4 Frozen Baseline Report (`R2D2-SC` Default + Integrated Mode B / Mode D)",
        "",
        f"- **Frozen Commit:** `{commit_sha}`",
        f"- **Default observation mode:** `{DEFAULT_OBSERVATION_MODE}` (`R2D2-SC`)",
        f"- **R2D2-SC checkpoint SHA-256:** `{ckpt_sha}`",
        f"- **Seeds:** `N = 100` (`30` original V3 seeds `124815..124844` + `70` new seeds `200001..200070`), `{shots}` shots/seed, `{rounds}` rounds",
        f"- **Host:** `{platform.platform()}` (`Python {sys.version.split()[0]}`, `{os.cpu_count()}` vCPU)",
        "",
        "| Scenario | Static | Mode B (`proj=off`) | Mode D (`proj=on`) | **SC Gated B/D** | % Chose D | Edits (B/D/Gated) | False-Pair (D→Gated) | `Gated - D` | Holm `p` |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for r in csv_rows:
        lines.append(
            f"| `{r['scenario']}` | {r['static_ler']:.4f} | {r['mode_b_ler']:.4f} | {r['mode_d_ler']:.4f} | "
            f"**{r['sc_gated_bd_ler']:.4f}** | {r['pct_chose_mode_d']:.0f}% | {r['edits_b']:.1f}/{r['edits_d']:.1f}/{r['edits_gated']:.1f} | "
            f"{r['fp_mode_d']:.2f}→{r['fp_gated_bd']:.2f} | {r['delta_gated_minus_d']:+.4f} ({r['rel_imp_pct']:+.1f}%) | {r['wilcoxon_p_holm']} |"
        )
    (out_root / "FROZEN_BASELINE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Manifest
    arts = {str(p): _sha256(p) for p in sorted(out_root.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    (out_root / "manifests" / "manifest.json").write_text(json.dumps({"commit": commit_sha, "artifacts": arts}, indent=2) + "\n", encoding="utf-8")

    print(f"[DONE V4 SC+B/D FROZEN] elapsed={time.perf_counter()-t_start:.1f}s artifacts={len(arts)}")
    for r in csv_rows:
        print(f"  {r['scenario']:26s} B={r['mode_b_ler']:.4f} D={r['mode_d_ler']:.4f} G={r['sc_gated_bd_ler']:.4f} (%D={r['pct_chose_mode_d']:5.1f}%) FP={r['fp_mode_d']:.2f}->{r['fp_gated_bd']:.2f} p_holm={r['wilcoxon_p_holm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
