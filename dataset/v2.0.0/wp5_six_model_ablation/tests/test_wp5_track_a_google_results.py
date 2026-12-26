"""WP5 Verification Tests: Track A Google Sycamore d=3 Supervised, RL, and Baseline Outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WP5_RES = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "results"


def test_track_a_committed_results_when_present() -> None:
    sum_path = WP5_RES / "wp5_ablation_summary.json"
    if not sum_path.is_file():
        return
    data = json.loads(sum_path.read_text(encoding="utf-8"))
    rows = data["track_a"]["summary_rows"]
    by_name = {r["model"]: r for r in rows}

    for mid in ("mlp", "lstm", "st_transformer", "gnn", "dqn", "r2d2", "google_pymatching", "google_correlated_matching", "avid_eb_llr_compatible", "static_majority_prior"):
        assert mid in by_name
        assert by_name[mid]["shots"] == 52000
        assert 0.0 < by_name[mid]["ler"] < 0.6
        assert by_name[mid]["exp_clustered_ci95_lo"] <= by_name[mid]["ler"] <= by_name[mid]["exp_clustered_ci95_hi"]

    assert by_name["google_tensor_network"]["shots"] == 0
    assert data["track_a"]["tensor_network_coverage"] == 0.0

    with open(WP5_RES / "track_a_google_d3_per_experiment.csv", "r", encoding="utf-8") as fh:
        per_exp = list(csv.DictReader(fh))
    assert len(per_exp) == 10 * 104
