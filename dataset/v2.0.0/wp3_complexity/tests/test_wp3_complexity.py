"""Nested tests validating WP3 complexity and identifiability deliverables under dataset/wp3_complexity/."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test

WP3_RESULT_FILES = (
    "variance_decomposition.csv",
    "regime_drift_and_cv.csv",
    "parameter_sensitivity_fim.csv",
    "identifiability_diagnostics.csv",
    "profile_likelihood_scans.csv",
    "effective_dof_summary.csv",
    "learning_curve.csv",
    "evidence_matrix.csv",
    "wp3_complexity_summary.json",
)

WP3_PLOT_FILES = (
    "variance_decomposition.png",
    "cv_scheme_comparison.png",
    "profile_likelihood_scans.png",
    "fisher_spectrum_and_condition.png",
    "effective_dof_and_ridge.png",
    "learning_curve.png",
)


def test_wp3_artifacts_and_protocol_docs_exist() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp3_dir = ctx["wp3_dir"]
    ds_root = ctx["dataset_root"]

    assert (wp3_dir / "WP3_REPORT.md").is_file()
    assert (wp3_dir / "logs" / "wp3_complexity.log").is_file()
    assert (ds_root / "manifests" / "DATASET_MANIFEST.json").is_file()
    assert (ds_root / "reports" / "AVID_DQ_PROTOCOL_AND_CORRECTIONS.md").is_file()
    assert (ds_root / "reports" / "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md").is_file()
    for fname in WP3_RESULT_FILES:
        assert (wp3_dir / "results" / fname).is_file(), f"Missing WP3 result file: {fname}"
    for pname in WP3_PLOT_FILES:
        pf = wp3_dir / "plots" / pname
        assert pf.is_file() and pf.stat().st_size > 10000, f"Missing/tiny WP3 plot: {pname}"


def test_wp3_summary_validity() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    assert summary["predetermined_models_allowed"] is False
    assert len(summary["model_selection_evidence_matrix"]) >= 5
    assert len(summary["candidate_rankings"]) == 4
