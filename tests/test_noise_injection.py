"""V4 Test — Seeded AR(1)/OU noise generation & double-counting guard (E3)."""

import numpy as np
import pytest

from simulation.stimulus.hardware.noise.noise_process_generator import generate_ar1_series, generate_ou_series
from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories
from simulation.stimulus.hardware.noise.stochastic_fault_injector import filter_and_validate_events
from simulation.stimulus.hardware.noise.temporal_noise_model import build_regime_schedule
from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent


def test_noise_processes_replay_and_double_count_guard() -> None:
    a1 = generate_ar1_series(50, mean=1.5e5, rho=0.85, sigma=2e4, seed=2026)
    a2 = generate_ar1_series(50, mean=1.5e5, rho=0.85, sigma=2e4, seed=2026)
    assert np.array_equal(a1, a2)
    ou = generate_ou_series(50, mean=1.0e5, theta=0.2, sigma=1e4, dt=0.1, seed=2026)
    assert np.all(ou >= 0.0)

    sp = generate_sparse_coupling_trajectories([(0, 1), (1, 2), (3, 4), (4, 5), (6, 7)], n_steps=16, active_k=3, seed=2026)
    assert sp.zz_hz.shape == (3, 16)
    reg = build_regime_schedule(12, mode="mixed_transitions", seed=2026)
    assert len(reg.transition_epochs()) == 3

    # Coherent-owned edge must reject independent stochastic injection
    with pytest.raises(ValueError, match="Double-counting forbidden"):
        filter_and_validate_events(
            [CorrelatedPairEvent((0, 1), "ZZ", 0.05, "cx", "iid", "declared_synthetic_assumption")],
            allowed_edges={(0, 1)},
            coherent_owned_edges={(0, 1)},
        )
