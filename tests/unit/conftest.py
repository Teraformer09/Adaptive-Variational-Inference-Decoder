"""Shared pytest fixtures, deterministic RNGs, and markers for AVID V4 unit tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from simulation.reference.code_model.code_registry import load_code_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_D3_CAL = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
FIXTURE_D5_CAL = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def d3_profile():
    return load_code_profile(3)


@pytest.fixture(scope="session")
def d5_profile():
    return load_code_profile(5)


@pytest.fixture(scope="session")
def d3_calibration_path() -> Path:
    return FIXTURE_D3_CAL


@pytest.fixture(scope="session")
def d5_calibration_path() -> Path:
    return FIXTURE_D5_CAL


@pytest.fixture
def deterministic_rng() -> np.random.Generator:
    """Fresh deterministic PCG64 RNG per test (seed=2027)."""
    return np.random.default_rng(2027)
