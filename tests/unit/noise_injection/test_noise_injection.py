"""T44 — Unit tests for noise modules, noise_channel_v2 contract, replay & double-count guard."""

from pathlib import Path
import pytest
import yaml

from simulation.stimulus.hardware.noise.calibration_noise_builder import build_noise_model_from_calibration
from simulation.stimulus.hardware.noise.correlated_noise_model import CorrelatedPairEvent
from simulation.stimulus.hardware.noise.single_qubit_noise import SingleQubitLocationFault
from simulation.stimulus.hardware.noise.stochastic_fault_injector import filter_and_validate_events
from simulation.stimulus.hardware.noise.temporal_noise_model import build_regime_schedule
from simulation.stimulus.hardware.noise.noise_process_generator import generate_ar1_series
from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories
from simulation.stimulus.hardware.noise.spectator_crosstalk import build_spectator_events

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_noise_channel_v2_and_all_noise_components() -> None:
    c = yaml.safe_load((REPO_ROOT / "architecture/contracts/noise_channel_v2.yaml").read_text())
    assert c["contract_id"] == "noise_channel_v2"
    f = SingleQubitLocationFault(0, "idle", 0.01, 0.01, 0.01, 0)
    f.validate()
    assert f.total_rate() == pytest.approx(0.03)
    assert len(generate_ar1_series(8, mean=1.0, rho=0.5, sigma=0.1, seed=1)) == 8
    assert generate_sparse_coupling_trajectories([(0, 1)], n_steps=8, active_k=1, seed=1).zz_hz.shape == (1, 8)
    assert len(build_spectator_events({0}, [(0, 1)], spectator_rate=0.01)) == 1
    assert len(build_regime_schedule(8, mode="burst", seed=1).labels) == 8
    assert build_noise_model_from_calibration is not None

    with pytest.raises(ValueError, match="Double-counting"):
        filter_and_validate_events(
            [CorrelatedPairEvent((0, 1), "ZZ", 0.02, "cx", "iid", "declared_synthetic_assumption")],
            allowed_edges={(0, 1)},
            coherent_owned_edges={(0, 1)},
        )
