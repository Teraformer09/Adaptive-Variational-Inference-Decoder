"""WP4 Test 3: Temporal round dynamics, drift slope, and autocorrelation validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp4_feature_mapping import compute_compat12_from_round_matrix

WP4_DIR = Path(__file__).resolve().parents[1]


def test_temporal_compat12_detects_positive_drift_and_acf() -> None:
    # Monotonically increasing detection rate across 25 rounds -> positive slope (idx 8) & positive ACF (idx 7)
    rng = np.random.default_rng(91)
    p_t = np.linspace(0.05, 0.45, 25)[:, None]
    rounds_mat = (rng.random(size=(25, 8)) < p_t).astype(np.float64)
    c12 = compute_compat12_from_round_matrix(rounds_mat)
    assert c12.shape == (12,)
    assert c12[8] > 0.05  # drift slope
    assert c12[7] > 0.10  # lag-1 ACF


def test_wp4_t3_committed_results_when_present() -> None:
    summary_p = WP4_DIR / "results" / "wp4_validation_summary.json"
    if not summary_p.is_file():
        assert (WP4_DIR / "configs" / "comparison_policy.yaml").is_file()
        return

    assert (WP4_DIR / "plots" / "fig_wp4_t3_temporal_dynamics_and_acf.png").stat().st_size > 10000
    rows = list(csv.DictReader((WP4_DIR / "results" / "t3_temporal_summary_metrics.csv").open(encoding="utf-8")))
    names = {r["series_name"] for r in rows}
    assert {"google_d3_Z_r25", "google_d3_X_r25", "google_d5_Z_r25", "google_d5_X_r25"}.issubset(names)
    assert {"avid_stationary_r25_block", "avid_correlated_r25_block", "avid_burst_r25_block", "avid_drifting_r25_block"}.issubset(names)
