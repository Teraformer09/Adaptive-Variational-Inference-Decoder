"""T22 — Stationary AR(1) mean, variance, lag-1 autocorrelation & rho=0 limit."""

import numpy as np
import pytest

from simulation.stimulus.hardware.noise.noise_process_generator import generate_ar1_series


def test_ar1_stationary_statistics_and_rho_zero() -> None:
    n = 15000
    rho = 0.8
    sigma = 0.05
    # Pass clip_min=None for unbiased Gaussian stationary check
    x = generate_ar1_series(n, mean=0.0, rho=rho, sigma=sigma, seed=2027, clip_min=None, stationary_init=True)
    assert abs(float(x.mean())) < 0.01
    assert abs(float(x.std()) - sigma) < 0.008
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(ac1 - rho) < 0.03

    w = generate_ar1_series(n, mean=0.0, rho=0.0, sigma=sigma, seed=2028, clip_min=None, stationary_init=True)
    ac1_w = float(np.corrcoef(w[:-1], w[1:])[0, 1])
    assert abs(ac1_w) < 0.04


def test_ar1_invalid_rho_rejected() -> None:
    with pytest.raises(ValueError):
        generate_ar1_series(10, mean=0.0, rho=1.0, sigma=0.1, seed=1)
