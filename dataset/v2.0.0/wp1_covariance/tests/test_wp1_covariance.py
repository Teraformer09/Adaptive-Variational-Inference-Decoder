"""Nested tests validating WP1 covariance deliverables under dataset/wp1_covariance/."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test

WP1_RESULT_FILES = (
    "structural_profile.json",
    "pearson_corr_matrix.csv",
    "spearman_corr_matrix.csv",
    "kendall_corr_matrix.csv",
    "mutual_information_matrix.csv",
    "covariance_matrix.csv",
    "partial_corr_matrix.csv",
    "eigen_spectrum.csv",
    "vif_summary.csv",
    "ledoit_wolf_cov.csv",
    "temporal_acf_pacf.csv",
    "temporal_ccf_xz.csv",
    "parameter_diagnostics.csv",
    "fisher_information_summary.json",
    "wp1_covariance_summary.json",
)

WP1_PLOT_FILES = (
    "pearson_spearman_kendall_heatmaps.png",
    "mutual_information_heatmap.png",
    "covariance_eigen_spectrum.png",
    "temporal_acf_pacf.png",
    "xz_cross_correlation.png",
    "parameter_posterior_correlations.png",
    "fim_spectrum_and_vif.png",
)


def test_wp1_artifacts_and_logs_exist() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp1_dir = ctx["wp1_dir"]

    assert (wp1_dir / "WP1_REPORT.md").is_file()
    assert (wp1_dir / "logs" / "wp1_covariance.log").is_file()
    for fname in WP1_RESULT_FILES:
        assert (wp1_dir / "results" / fname).is_file(), f"Missing WP1 result file: {fname}"
    for pname in WP1_PLOT_FILES:
        pf = wp1_dir / "plots" / pname
        assert pf.is_file() and pf.stat().st_size > 10000, f"Missing/tiny WP1 plot: {pname}"


def test_wp1_summary_structure_and_metrics() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp1_dir"] / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    sp = summary["structural_profile"]
    assert sp["independent_trajectories"] == ctx["expected_trajectories"]
    assert sp["total_records"] == ctx["expected_trajectories"] * ctx["expected_rounds"]

    bcov = summary["binary_syndrome_cov"]
    ocov = summary["epoch_obs82_cov"]
    assert bcov["is_binary"] is True
    assert math.isfinite(bcov["cov09_vif_max"]) and bcov["cov09_vif_max"] >= 1.0
    assert 0.0 <= ocov["cov10_ledoit_wolf_shrinkage"] <= 1.0
    assert ocov["cov08_condition_number_lw"] <= ocov["cov08_condition_number_sample"] + 1e-9
    assert summary["parameter_covariance"]["jacobian_rank_gt_1e8"] >= 9
