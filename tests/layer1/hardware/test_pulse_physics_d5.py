"""WP 2.4 / Gate G4 — d=5 Pulse-Physics Hamiltonian Sweep & Invariants Tests."""

from __future__ import annotations

from pathlib import Path

from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.pulse_physics.pulse_experiment_runner import (
    run_pulse_pair_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d5_bulk_and_boundary_pulse_edge_invariants() -> None:
    cal = load_calibration_from_json(FIXTURE_D5)
    for pair in [(25, 0), (37, 12)]:
        res = run_pulse_pair_experiment(
            cal,
            pair=pair,
            gate_name="cx",
            drive_amp_q0_hz=8.0e5,
            zz_hz=2.0e5,
            xx_hz=4.0e4,
            xz_hz=2.0e4,
            pulse_shape="gaussian",
            timesteps=28,
        )
        assert res.calibration_snapshot_hash == cal.snapshot_hash
        assert res.perturbed_evolution.unitarity_defect < 1e-11
        assert res.perturbed_evolution.trace_defect < 1e-11
        assert res.perturbed_evolution.convergence_error_2x < 1e-3
        assert res.error_summary["average_gate_infidelity"] > 0.0
