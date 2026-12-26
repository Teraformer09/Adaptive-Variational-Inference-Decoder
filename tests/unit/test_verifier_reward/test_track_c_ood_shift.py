"""Unit tests verifying WP5 Track C OOD shift benchmark integrity and SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "track_c_ood_shift"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_track_c_manifest_and_core_findings() -> None:
    man = json.loads((OUT_DIR / "sha256_manifest.json").read_text(encoding="utf-8"))
    for fname, meta in man["files"].items():
        p = OUT_DIR / fname
        assert p.is_file(), f"Missing Track C artifact: {p}"
        assert _sha256(p) == meta["sha256"], f"Hash mismatch: {fname}"

    data = json.loads((OUT_DIR / "track_c_summary.json").read_text(encoding="utf-8"))
    assert data["total_test_rounds"] == 4 * 20 * 16 * 256
    rows = {(r["shift"], r["model"]): r for r in data["rows"]}

    # On unseen_pairs and migrating_pair, adaptive r2d2_arm3_5stage beats every frozen supervised model
    for sh in ("unseen_pairs", "migrating_pair"):
        a3 = rows[(sh, "r2d2_arm3_5stage")]["z_ler_pct"]
        for sup in ("sup_source_bayes_lut", "sup_mlp_numpy", "sup_gnn_numpy", "sup_lstm_numpy", "sup_attn_numpy"):
            assert a3 < rows[(sh, sup)]["z_ler_pct"] - 3.0, f"Expected arm3 < {sup} - 3pp on {sh}"
        assert a3 >= rows[(sh, "oracle_test_bayes_floor")]["z_ler_pct"] - 0.05

    # On abrupt_burst, online adaptive joint_dp_proj & avid_eb_heuristic beat every frozen supervised model;
    # stationary-only trained r2d2_arm3_5stage stays conservative (honest training-diversity finding)
    for adapt in ("joint_dp_proj", "avid_eb_heuristic"):
        val = rows[("abrupt_burst", adapt)]["z_ler_pct"]
        for sup in ("sup_source_bayes_lut", "sup_mlp_numpy", "sup_gnn_numpy", "sup_lstm_numpy", "sup_attn_numpy"):
            assert val < rows[("abrupt_burst", sup)]["z_ler_pct"] - 3.0, f"Expected {adapt} < {sup} - 3pp on abrupt_burst"
    assert rows[("abrupt_burst", "r2d2_arm3_5stage")]["z_ler_pct"] > rows[("abrupt_burst", "joint_dp_proj")]["z_ler_pct"] + 4.0

    # On alias_flip, explicitly calibrated N=256 hybrid_ab strongly beats unlabeled arm3
    assert rows[("alias_flip", "r2d2_arm3+hybrid_ab256")]["z_ler_pct"] < rows[("alias_flip", "r2d2_arm3_5stage")]["z_ler_pct"] - 3.0
