"""T19 — Seeded J/K/L coupling bounds, continuity, and length validation."""

import numpy as np
import pytest

from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_coupling_series_nonnegative_and_length_checked() -> None:
    tr = generate_sparse_coupling_trajectories([(0, 1), (1, 2)], n_steps=20, active_k=2, seed=2027)
    assert np.all(tr.zz_hz >= 0.0)
    assert np.all(tr.xx_hz >= 0.0)
    assert np.all(tr.xz_hz >= 0.0)
    assert np.all(np.isfinite(tr.zz_hz))

    with pytest.raises(ValueError, match="lengths must match"):
        execute_time_varying_pulse_pair((0, 1), zz_hz_series=np.zeros(5), timesteps=20)
