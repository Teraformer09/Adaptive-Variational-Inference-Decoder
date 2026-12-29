"""WP 3.4–3.5 / Gates G6–G7 — Aer -> SyndromeTrajectory -> Packet -> AVID Integration Tests."""

from __future__ import annotations

from pathlib import Path

from simulation.pipeline.experiment_orchestrator import run_stage3_experiment
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d3_aer_to_avid_end_to_end_reproducible() -> None:
    cal = load_calibration_from_json(FIXTURE_D3)
    m1 = run_stage3_experiment(3, cal, seeds=(2026, 2027), rounds=2, shots_per_seed=32)
    m2 = run_stage3_experiment(3, cal, seeds=(2026, 2027), rounds=2, shots_per_seed=32)
    assert m1["trajectory_hashes"] == m2["trajectory_hashes"]
    assert m1["truth_sidecar_separated"] is True
    assert m1["rtl_support_boundary"]["d5_rtl_supported"] is False
    assert all(c["v1_validation"]["is_valid"] and c["v2_validation"]["is_valid"] for c in m1["packet_roundtrip_checks"])
    assert len(m1["matched_decoder_comparison"]) == 3


def test_d5_aer_to_avid_software_boundary_only() -> None:
    cal = load_calibration_from_json(FIXTURE_D5)
    m = run_stage3_experiment(5, cal, seeds=(2026, 2027), rounds=2, shots_per_seed=32)
    assert m["distance"] == 5
    assert m["rtl_support_boundary"]["d5_rtl_supported"] is False
    assert m["rtl_support_boundary"]["evaluation_mode"] == "software_boundary_only"
    assert all(c["v2_validation"]["is_valid"] for c in m["packet_roundtrip_checks"])
    assert all("v1_validation" not in c for c in m["packet_roundtrip_checks"])
