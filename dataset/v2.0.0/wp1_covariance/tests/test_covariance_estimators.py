"""Unit & mathematical property tests for WP1 sample covariance and Ledoit-Wolf shrinkage."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp1_covariance import ledoit_wolf_shrinkage


def test_ledoit_wolf_reduces_condition_number_and_is_spd() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 64))
    shrunk, rho, sample = ledoit_wolf_shrinkage(X)
    assert 0.0 <= rho <= 1.0
    eigs_s = np.linalg.eigvalsh(sample)
    eigs_lw = np.linalg.eigvalsh(shrunk)
    assert np.min(eigs_lw) > 0.0
    assert (np.max(eigs_lw) / np.min(eigs_lw)) < 1e4
    assert np.max(eigs_s) > 0.0


def test_ledoit_wolf_matches_sklearn_when_installed_or_analytic_identity() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(120, 12)) @ rng.normal(size=(12, 12))
    shrunk, rho, sample = ledoit_wolf_shrinkage(X)
    # Verify exact closed-form convex combination (1-rho)*sample + rho*mu*I
    mu = np.trace(sample) / 12.0
    expected = (1.0 - rho) * sample + rho * mu * np.eye(12)
    assert np.allclose(shrunk, expected, atol=1e-12)

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.covariance import LedoitWolf

        sk = LedoitWolf(assume_centered=False).fit(X)
        assert abs(float(sk.shrinkage_) - rho) < 1e-6
        assert np.allclose(sk.covariance_, shrunk, atol=1e-6)
