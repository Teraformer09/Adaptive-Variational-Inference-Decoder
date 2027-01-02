"""WP 1.1 / Gate G1 — Rotated d=3 Surface Code Profile & Tanner Graph Tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.code_model.code_validator import (
    compute_profile_hash,
    validate_code_profile,
)
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_rotated_d3_profile_matches_canonical_contracts() -> None:
    profile = load_code_profile("rotated_surface_d3")
    by_dist = load_code_profile(3)
    assert profile.profile_hash == by_dist.profile_hash
    assert profile.distance == 3
    assert profile.n_data == 9
    assert profile.n_x_checks == 4
    assert profile.n_z_checks == 4
    assert profile.n_checks_per_round == 8

    hx_ref = json.loads((REPO_ROOT / "architecture/code_model/Hx.json").read_text())["d3"]["matrix"]
    hz_ref = json.loads((REPO_ROOT / "architecture/code_model/Hz.json").read_text())["d3"]["matrix"]
    lo_ref = json.loads((REPO_ROOT / "architecture/code_model/logical_operators.json").read_text())["d3"]
    assert profile.code.Hx.tolist() == hx_ref
    assert profile.code.Hz.tolist() == hz_ref
    assert profile.code.logical_X[0].tolist() == lo_ref["logical_X_vector"]
    assert profile.code.logical_Z[0].tolist() == lo_ref["logical_Z_vector"]


def test_rotated_d3_algebra_and_tanner_graph() -> None:
    profile = load_code_profile(3)
    report = validate_code_profile(profile.code)
    assert report["all_checks_passed"], report["errors"]
    assert report["css_commutes_mod2"] is True
    assert report["rank_Hx"] == 4
    assert report["rank_Hz"] == 4
    assert report["n_logical"] == 1
    assert report["logical_X_Z_anticommute"] is True
    assert report["logical_X_weight"] == 3
    assert report["logical_Z_weight"] == 3

    tx = profile.tanner_graph("X")
    tz = profile.tanner_graph("Z")
    assert tx.n_checks == 4 and tx.n_data == 9 and tx.max_check_degree == 4
    assert tz.n_checks == 4 and tz.n_data == 9 and tz.max_check_degree == 4
    assert len(tx.edges) == int(np.sum(profile.code.Hx))
    assert len(tz.edges) == int(np.sum(profile.code.Hz))


def test_rotated_d3_tampered_profile_hash_rejected() -> None:
    raw = json.loads((REPO_ROOT / "architecture/code_model/rotated_surface_d3.json").read_text())
    assert compute_profile_hash(raw) == raw["profile_hash"]
    tampered = dict(raw)
    tampered["profile_hash"] = "0" * 64
    rep = validate_code_profile(build_rotated_d3_code(), profile_dict=tampered, verify_stored_hash=True)
    assert not rep["all_checks_passed"]
    assert any("profile_hash mismatch" in e for e in rep["errors"])


def test_unknown_profile_distance_raises() -> None:
    with pytest.raises(KeyError):
        load_code_profile(7)
