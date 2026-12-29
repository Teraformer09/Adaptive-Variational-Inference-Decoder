"""WP 3.2 & 3.4 / Gate G5–G6 — Runtime Dry-Run -> AVID Boundary Refusal Test."""

from __future__ import annotations

from pathlib import Path

import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.adapters.result_to_trajectory import (
    execution_result_to_trajectory,
)
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.execution.runtime_executor import run_runtime_execution

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_runtime_inconclusive_dry_run_cannot_be_faked_as_trajectory() -> None:
    profile = load_code_profile(3)
    cal = load_calibration_from_json(FIXTURE_D3)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    rt = run_runtime_execution(
        built.circuit,
        circuit_hash=built.logical_circuit_hash,
        backend_name=cal.backend_name,
        shots=32,
        seed=2026,
        dry_run=True,
    )
    assert rt.status == "INCONCLUSIVE"
    assert rt.execution_class == "hardware"
    with pytest.raises(ValueError, match="non-PASS or empty"):
        execution_result_to_trajectory(rt, profile, trajectory_id="bad_rt", rounds=2)
