"""WP4 Test 4: Compatible logical decoding benchmark and paired McNemar verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp4_feature_mapping import expected_calibration_error, mcnemar_exact_or_chi2, wilson_ci

WP4_DIR = Path(__file__).resolve().parents[1]


def test_mcnemar_wilson_and_ece_primitives() -> None:
    y = np.array([0] * 80 + [1] * 20, dtype=np.uint8)
    pred_good = y.copy()
    pred_bad = np.zeros(100, dtype=np.uint8)
    mc = mcnemar_exact_or_chi2(pred_good, pred_bad, y)
    assert mc["n01_a_better"] == 20 and mc["n10_b_better"] == 0 and mc["p_value"] < 1e-4

    p, lo, hi = wilson_ci(12, 100)
    assert abs(p - 0.12) < 1e-12 and 0.0 < lo < p < hi < 0.25
    assert expected_calibration_error(y, y.astype(np.float64)) < 1e-12


def test_wp4_t4_committed_results_when_present() -> None:
    summary_p = WP4_DIR / "results" / "wp4_validation_summary.json"
    if not summary_p.is_file():
        return

    assert (WP4_DIR / "plots" / "fig_wp4_t4_decoder_ler_comparison.png").stat().st_size > 10000
    rows = list(csv.DictReader((WP4_DIR / "results" / "t4_logical_decoding_benchmarks.csv").open(encoding="utf-8")))
    decs = {r["decoder"] for r in rows}
    assert {"static_majority_prior", "avid_eb_llr_compatible", "google_pymatching", "google_correlated_matching"}.issubset(decs)
    for r in rows:
        assert 0.0 <= float(r["wilson_ci95_lo"]) <= float(r["ler"]) <= float(r["wilson_ci95_hi"]) <= 1.0
