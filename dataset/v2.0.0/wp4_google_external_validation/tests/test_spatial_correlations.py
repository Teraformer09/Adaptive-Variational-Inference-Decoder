"""WP4 Test 2: Spatial correlation, mutual information, and group MMD^2 verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp4_feature_mapping import binary_phi_and_mi, mmd2_permutation

WP4_DIR = Path(__file__).resolve().parents[1]


def test_spatial_phi_mi_and_group_mmd_math() -> None:
    rng = np.random.default_rng(7)
    x0 = rng.integers(0, 2, size=500, dtype=np.uint8)
    x1 = x0.copy()
    x2 = rng.integers(0, 2, size=500, dtype=np.uint8)
    phi, mi, cov = binary_phi_and_mi(np.column_stack([x0, x1, x2]))
    assert phi[0, 1] > 0.99 and mi[0, 1] > 0.65
    assert abs(phi[0, 2]) < 0.15 and cov.shape == (3, 3)

    c1 = rng.normal(0.0, 1.0, size=(12, 12))
    c2 = rng.normal(1.5, 1.0, size=(12, 12))
    mmd_val, p_val = mmd2_permutation(c1, c2, n_perm=99, seed=4)
    assert mmd_val > 0.05 and p_val <= 0.02


def test_wp4_t2_committed_results_and_limitation_when_present() -> None:
    summary_p = WP4_DIR / "results" / "wp4_validation_summary.json"
    if not summary_p.is_file():
        assert (WP4_DIR / "reports" / "WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md").is_file()
        return

    assert (WP4_DIR / "plots" / "fig_wp4_t2_spatial_correlations_and_mi.png").stat().st_size > 10000
    rows = list(csv.DictReader((WP4_DIR / "results" / "t2_spatial_correlation_metrics.csv").open(encoding="utf-8")))
    assert len(rows) == 8
    mats = json.loads((WP4_DIR / "results" / "t2_correlation_matrices_d3.json").read_text(encoding="utf-8"))
    assert "do not independently identify physical xx, xz, or zz crosstalk" in mats["scientific_limitation_note"].lower()
    assert len(mats["google_d3_Z_bulk8"]["phi"]) == 8
