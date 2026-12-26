"""WP5 Verification Tests: Track B AVID-DQ Supervised Decoding and Closed-Loop RL Control."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WP5_RES = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "results"


def test_track_b_committed_results_when_present() -> None:
    sum_path = WP5_RES / "wp5_ablation_summary.json"
    if not sum_path.is_file():
        return
    data = json.loads(sum_path.read_text(encoding="utf-8"))
    tb = data["track_b"]

    b1 = {r["model"]: r for r in tb["b1_supervised_rows"]}
    for mid in ("avid_dq_static_lut_z", "mlp", "lstm", "st_transformer", "gnn"):
        assert mid in b1
        assert b1[mid]["test_shots"] == 131072
        assert 0.0 <= b1[mid]["z_ler"] < 0.5

    b2 = {r["policy"]: r for r in tb["b2_closed_loop_rows"]}
    for pol in ("static_prior_k3", "avid_eb_heuristic", "dqn_trained", "r2d2_trained", "r2d2_v2_frozen_82d"):
        assert pol in b2
        assert b2[pol]["trajectories"] == 32
        assert b2[pol]["total_qec_rounds"] == 131072
