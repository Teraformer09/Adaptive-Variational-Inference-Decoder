"""T23 — Ornstein-Uhlenbeck mean reversion, stationary variance & autocorrelation."""

import numpy as np

from simulation.stimulus.hardware.noise.noise_process_generator import generate_ou_series


def test_ou_mean_reversion_and_stationary_variance() -> None:
    mean = 1.0
    theta = 0.5
    sigma = 0.1
    dt = 0.1
    x = generate_ou_series(20000, mean=mean, theta=theta, sigma=sigma, dt=dt, seed=2027, clip_min=0.0)
    # Theoretical stationary std = sqrt(sigma^2 / (2*theta)) = 0.1
    expected_std = np.sqrt(sigma * sigma / (2.0 * theta))
    assert abs(float(x.mean()) - mean) < 0.02
    assert abs(float(x.std()) - expected_std) < 0.02
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(ac1 - np.exp(-theta * dt)) < 0.03
