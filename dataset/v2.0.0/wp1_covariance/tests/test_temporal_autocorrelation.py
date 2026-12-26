"""Tests for TMP-01..07: ACF, PACF, Ljung-Box, KPSS, and lagged MI."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp1_covariance import acf_pacf_and_temporal_suite


def test_ar1_vs_white_noise_acf_pacf_and_ljung_box() -> None:
    rng = np.random.default_rng(77)
    n = 128
    white = rng.normal(size=n)
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.85 * ar1[t - 1] + 0.3 * rng.normal()

    t_w = acf_pacf_and_temporal_suite(white, white, max_lag=6)
    t_a = acf_pacf_and_temporal_suite(ar1, ar1, max_lag=6)

    assert t_a["tmp01_acf"][0] > 0.65
    assert t_a["tmp04_ljung_box_p"] < 1e-6
    assert t_w["tmp01_acf"][0] < 0.35
    # AR(1) PACF cuts off after lag 1
    assert abs(t_a["tmp02_pacf"][0]) > abs(t_a["tmp02_pacf"][2]) + 0.3
