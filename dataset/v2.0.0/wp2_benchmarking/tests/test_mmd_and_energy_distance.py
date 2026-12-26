"""Tests for permutation-calibrated RBF MMD^2 and Energy distance."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp2_benchmarking import mmd_and_energy_trajectory_perm


def test_mmd_and_energy_separate_same_vs_shifted_clouds() -> None:
    rng = np.random.default_rng(101)
    X = rng.normal(0.0, 1.0, size=(20, 6))
    Y_same = rng.normal(0.0, 1.0, size=(20, 6))
    Y_shift = rng.normal(2.0, 1.0, size=(20, 6))

    r_same = mmd_and_energy_trajectory_perm(X, Y_same, n_perm=199, seed=1)
    r_shift = mmd_and_energy_trajectory_perm(X, Y_shift, n_perm=199, seed=1)

    assert r_same["mmd_p"] > 0.05
    assert r_shift["mmd_p"] <= 0.01
    assert r_shift["mmd2"] > r_same["mmd2"]
    assert r_shift["energy"] > r_same["energy"]
