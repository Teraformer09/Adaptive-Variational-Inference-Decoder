"""T71 — Theoretical benchmark: independent noise limit (zero pair coupling -> zero pair audit)."""

from pathlib import Path
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.noise.calibration_noise_builder import build_noise_model_from_calibration

REPO_ROOT = Path(__file__).resolve().parents[3]
CAL3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_independent_noise_limit_has_zero_correlated_entries() -> None:
    cal = load_calibration_from_json(CAL3)
    nm = build_noise_model_from_calibration(cal, gate_scale=1.0, readout_scale=1.0, correlated_events=())
    assert nm.validation_report["is_valid"] is True
    assert len(nm.correlated_audit) == 0
