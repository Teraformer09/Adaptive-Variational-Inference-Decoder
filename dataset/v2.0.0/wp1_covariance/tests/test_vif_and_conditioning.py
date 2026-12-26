"""Tests for COV-07..09: eigenvalue spectrum, condition number, and VIF multicollinearity."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp1_covariance import compute_covariance_battery


def test_vif_and_condition_number_explode_under_collinearity() -> None:
    rng = np.random.default_rng(11)
    x1 = rng.normal(size=200)
    x2 = rng.normal(size=200)
    x3_collinear = 2.0 * x1 - x2 + 1e-4 * rng.normal(size=200)
    res_orth = compute_covariance_battery(np.column_stack([x1, x2]), ["x1", "x2"])
    res_col = compute_covariance_battery(np.column_stack([x1, x2, x3_collinear]), ["x1", "x2", "x3"])

    assert res_orth["cov09_vif_max"] < 2.0
    assert res_col["cov09_vif_max"] > 1e5
    assert res_col["cov08_condition_number_sample"] > res_orth["cov08_condition_number_sample"] * 1e4
    assert all(e >= -1e-12 for e in res_col["cov07_eigenvalues"])
