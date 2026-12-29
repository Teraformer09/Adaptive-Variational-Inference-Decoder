"""WP 2.4 / Gate G4 — d=3 Pulse-Physics Hamiltonian Invariants & Convergence Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.dynamics_backend import evolve_unitary
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import (
    TwoQubitHamiltonianSpec,
    assert_hermitian,
)
from simulation.stimulus.hardware.pulse_physics.pulse_experiment_runner import (
    run_pulse_pair_experiment,
)
from simulation.stimulus.hardware.pulse_physics.xx_xz_coupling_model import XXXZCouplingSpec
from simulation.stimulus.hardware.pulse_physics.zz_coupling_model import ZZCouplingSpec

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_d3_hamiltonian_hermiticity_and_zero_limits() -> None:
    non_herm = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="not Hermitian"):
        assert_hermitian(non_herm, label="bad")

    zz_h = ZZCouplingSpec(zz_hz=1.5e5).hamiltonian_rad_s()
    xxz_h = XXXZCouplingSpec(xx_hz=5e4, xz_hz=3e4).hamiltonian_rad_s()
    assert_hermitian(zz_h)
    assert_hermitian(xxz_h)

    # Zero-coupling and zero-drive limit must yield exact identity unitary
    zero_spec = TwoQubitHamiltonianSpec()
    env = ControlPulseEnvelope(shape="zero", duration_s=5.2e-7)
    res = evolve_unitary(zero_spec.build_drift(), zero_spec.build_drive_operator(), env, timesteps=16)
    assert res.hermiticity_defect == 0.0
    assert res.unitarity_defect < 1e-14
    assert res.trace_defect < 1e-14
    assert np.allclose(res.unitary, np.eye(4), atol=1e-14)


def test_d3_pulse_pair_uses_calibration_duration_and_converges() -> None:
    cal = load_calibration_from_json(FIXTURE_D3)
    res = run_pulse_pair_experiment(
        cal,
        pair=(9, 0),
        gate_name="cx",
        drive_amp_q0_hz=1.0e6,
        zz_hz=2.0e5,
        xx_hz=5.0e4,
        xz_hz=2.5e4,
        pulse_shape="gaussian",
        timesteps=32,
    )
    assert res.calibration_snapshot_hash == cal.snapshot_hash
    assert res.ideal_evolution.unitarity_defect < 1e-11
    assert res.perturbed_evolution.unitarity_defect < 1e-11
    assert res.perturbed_evolution.trace_defect < 1e-11
    assert res.perturbed_evolution.convergence_error_2x < 1e-3
    assert res.error_summary["average_gate_infidelity"] > 0.0
    assert res.error_summary["twirled_non_identity_probability"] > 0.0
    assert res.error_summary["discrepancy_class"] == "expected_coherent_vs_pauli_difference"
