"""Nested tests validating WP2 benchmarking deliverables under dataset/wp2_benchmarking/."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test

WP2_RESULT_FILES = (
    "integrity_audit.json",
    "distributional_similarity.csv",
    "regime_transition_metrics.csv",
    "label_ambiguity_summary.csv",
    "posterior_ambiguity_curve.csv",
    "bayes_error_floor.csv",
    "coverage_and_calibration.csv",
    "power_and_ess_summary.json",
    "wp2_benchmarking_summary.json",
)

WP2_PLOT_FILES = (
    "distributional_similarity_mmd_jsd.png",
    "regime_coverage_heatmap.png",
    "syndrome_ambiguity_rates.png",
    "posterior_entropy_calibration.png",
    "bayes_floor_vs_empirical.png",
    "power_and_ess_diagnostics.png",
)


def test_wp2_artifacts_and_logs_exist() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp2_dir = ctx["wp2_dir"]

    assert (wp2_dir / "WP2_REPORT.md").is_file()
    assert (wp2_dir / "logs" / "wp2_benchmarking.log").is_file()
    for fname in WP2_RESULT_FILES:
        assert (wp2_dir / "results" / fname).is_file(), f"Missing WP2 result file: {fname}"
    for pname in WP2_PLOT_FILES:
        pf = wp2_dir / "plots" / pname
        assert pf.is_file() and pf.stat().st_size > 10000, f"Missing/tiny WP2 plot: {pname}"


def test_wp2_summary_gates_and_scenarios() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp2_dir"] / "results" / "wp2_benchmarking_summary.json").read_text(encoding="utf-8"))
    for sc in ("stationary", "correlated", "burst", "drifting"):
        assert sc in summary["scenario_benchmark"]
    rows = summary["distribution_similarity_db01_to_db08"]
    assert len(rows) == 8
    heldout = [r for r in rows if r["scenario"] == "correlated" and r["split_b"] == "test"]
    assert len(heldout) == 1 and heldout[0]["interpretation"] == "intentional_heldout_generalization"
