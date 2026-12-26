"""Unit tests verifying WP5 Track D same-job weight-adaptation ablation artifacts & hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "track_d_weight_adapters"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_track_d_manifest_and_structure() -> None:
    man = json.loads((OUT_DIR / "sha256_manifest.json").read_text(encoding="utf-8"))
    for fname, meta in man["files"].items():
        p = OUT_DIR / fname
        assert p.is_file(), f"Missing Track D artifact: {p}"
        assert _sha256(p) == meta["sha256"], f"Hash mismatch: {fname}"

    data = json.loads((OUT_DIR / "track_d_summary.json").read_text(encoding="utf-8"))
    assert data["total_test_rounds"] == 5 * 12 * 16 * 256
    by_m = {r["model"]: r for r in data["rows"]}
    for required in (
        "oracle_true_theta_q78",
        "static_q78",
        "adapter_mlp",
        "adapter_lstm",
        "adapter_transformer",
        "adapter_gnn",
        "layer3_fit_proj",
        "r2d2_arm3_5stage",
        "r2d2_arm3+hybrid_ab256",
    ):
        assert required in by_m
    assert by_m["oracle_true_theta_q78"]["mean_4_nonalias_rmse"] == 0.0
    assert by_m["r2d2_arm3+hybrid_ab256"]["alias_flip_z3_ler_pct"] < by_m["r2d2_arm3_5stage"]["alias_flip_z3_ler_pct"] - 3.0
