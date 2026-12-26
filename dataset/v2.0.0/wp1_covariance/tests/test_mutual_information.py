"""Tests for discrete Shannon MI and continuous KSG mutual information."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp1_covariance import discrete_mutual_info_matrix, ksg_mutual_info


def test_discrete_mutual_info_identifies_copy_and_independence() -> None:
    rng = np.random.default_rng(123)
    b0 = rng.integers(0, 2, size=1000)
    b1 = b0.copy()
    b2 = rng.integers(0, 2, size=1000)
    mi = discrete_mutual_info_matrix(np.column_stack([b0, b1, b2]))
    assert mi[0, 1] > 0.65  # ~ ln(2) = 0.693 nats
    assert mi[0, 2] < 0.02


def test_ksg_mutual_info_monotonic_with_gaussian_correlation() -> None:
    rng = np.random.default_rng(55)
    n = 400
    cov_lo = np.array([[1.0, 0.0], [0.0, 1.0]])
    cov_hi = np.array([[1.0, 0.85], [0.85, 1.0]])
    xy_lo = rng.multivariate_normal([0.0, 0.0], cov_lo, size=n)
    xy_hi = rng.multivariate_normal([0.0, 0.0], cov_hi, size=n)
    mi_lo = ksg_mutual_info(xy_lo[:, 0], xy_lo[:, 1], k=5)
    mi_hi = ksg_mutual_info(xy_hi[:, 0], xy_hi[:, 1], k=5)
    expected_hi = -0.5 * math.log(1.0 - 0.85 ** 2)
    assert mi_lo < 0.1
    assert mi_hi > mi_lo + 0.35
    assert abs(mi_hi - expected_hi) < 0.25
