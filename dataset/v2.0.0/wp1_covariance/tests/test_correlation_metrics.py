"""Tests for COV-01..06: Pearson, Spearman, Kendall, sample covariance, and partial correlation."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp1_covariance import compute_covariance_battery


def test_monotonic_nonlinear_spearman_and_kendall_detect_dependence() -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(0.1, 4.0, size=256)
    y = np.exp(2.2 * x)
    z = rng.normal(size=256)
    X = np.column_stack([x, y, z])
    res = compute_covariance_battery(X, ["x", "exp_x", "indep"], is_binary=False)

    r_mat = np.array(res["cov01_matrix"])
    sp_mat = np.array(res["cov02_matrix"])
    kt_mat = np.array(res["cov03_matrix"])
    assert np.allclose(np.diag(r_mat), 1.0)
    assert np.allclose(r_mat, r_mat.T)
    assert sp_mat[0, 1] > 0.999
    assert kt_mat[0, 1] > 0.999
    assert abs(r_mat[0, 1]) < sp_mat[0, 1]


def test_partial_correlation_separates_indirect_chain() -> None:
    rng = np.random.default_rng(99)
    y = rng.normal(size=600)
    x = y + 0.25 * rng.normal(size=600)
    z = y + 0.25 * rng.normal(size=600)
    res = compute_covariance_battery(np.column_stack([x, y, z]), ["x", "y", "z"], is_binary=False)
    r_mat = np.array(res["cov01_matrix"])
    p_mat = np.array(res["cov06_partial_corr_matrix"])
    # x and z share marginal correlation via y, but partial correlation |rho(x,z|y)| is near 0
    assert r_mat[0, 2] > 0.75
    assert abs(p_mat[0, 2]) < 0.15
