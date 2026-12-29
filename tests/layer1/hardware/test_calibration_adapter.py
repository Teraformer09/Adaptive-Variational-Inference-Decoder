"""WP 1.2 / Gate G3 — Calibration Adapter & Schema Rejection Tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from simulation.stimulus.hardware.calibration.calibration_adapter import (
    load_calibration_from_dict,
    load_calibration_from_json,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_calibration_fixture_loads_and_hash_is_stable() -> None:
    snap_a = load_calibration_from_json(FIXTURE_D3)
    snap_b = load_calibration_from_json(FIXTURE_D3)
    assert snap_a.snapshot_hash == snap_b.snapshot_hash
    assert snap_a.n_qubits == 17
    assert "physical_zz_crosstalk_hz" in snap_a.unknown_fields


def test_calibration_rejects_secrets_and_bad_readout_matrix() -> None:
    raw = json.loads(FIXTURE_D3.read_text())
    with_secret = dict(raw)
    with_secret["ibm_api_token"] = "should_never_pass"
    with pytest.raises(ValueError, match="Secret-like key"):
        load_calibration_from_dict(with_secret)

    bad_ro = json.loads(FIXTURE_D3.read_text())
    bad_ro["qubits"][0]["readout_assignment_matrix"] = [[0.9, 0.2], [0.01, 0.99]]
    with pytest.raises(ValueError, match="sums to"):
        load_calibration_from_dict(bad_ro)


def test_calibration_records_missing_properties_explicitly() -> None:
    raw = {
        "backend_name": "partial_backend",
        "backend_version": "0.1",
        "source_type": "offline_fixture",
        "captured_at_utc": "2026-12-29T00:00:00+00:00",
        "n_qubits": 2,
        "basis_gates": ["cx", "rz", "sx"],
        "qubits": [{"qubit_index": 0}, {"qubit_index": 1, "t1_s": 1e-4}],
        "gate_properties": [{"gate": "cx", "qubits": [0, 1]}],
        "coupling_edges": [{"control": 0, "target": 1, "gate_name": "cx"}],
    }
    snap = load_calibration_from_dict(raw)
    assert "qubit_0.t1_s" in snap.unknown_fields
    assert "qubit_0.readout_assignment_matrix" in snap.unknown_fields
    assert "gate_cx_(0, 1).error_rate" in snap.unknown_fields
    assert snap.qubits[0].t1_s is None
