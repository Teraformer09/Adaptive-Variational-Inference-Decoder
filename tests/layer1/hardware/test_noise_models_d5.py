"""WP 2.2–2.3 / Gate G4 — d=5 Calibration-Aware & Correlated Noise Model Tests."""

from __future__ import annotations

from pathlib import Path

from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.logical_observables import extract_round_records_from_counts
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    build_noise_model_from_calibration,
)
from simulation.stimulus.hardware.noise_models.crosstalk_model import (
    CrosstalkSpec,
    build_crosstalk_events,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d5_calibration_and_correlated_noise_model() -> None:
    cal = load_calibration_from_json(FIXTURE_D5)
    assert cal.n_qubits == 49
    xt = build_crosstalk_events(
        [(25, 0), (37, 0), (38, 12)],
        CrosstalkSpec(zz_rate=0.02, xx_rate=0.005, xz_rate=0.003, provenance_label="declared_synthetic_assumption"),
    )
    built_nm = build_noise_model_from_calibration(cal, correlated_events=xt)
    assert built_nm.validation_report["is_valid"] is True
    assert built_nm.validation_report["n_readout_error_entries"] == 49
    assert len(built_nm.correlated_audit) == 3
    assert all(entry["factorized_into_singles"] is False for entry in built_nm.correlated_audit)


def test_d5_noisy_aer_24_check_syndromes() -> None:
    profile = load_code_profile(5)
    cal = load_calibration_from_json(FIXTURE_D5)
    spec = SurfaceCodeCircuitSpec(
        profile_id=profile.profile_id,
        distance=5,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
    )
    built = build_surface_code_circuit(profile, spec)
    tqc = transpile_to_isa(
        built,
        basis_gates=cal.basis_gates,
        coupling_edges=[(e.control, e.target) for e in cal.coupling_edges],
        optimization_level=0,
        seed_transpiler=2026,
    )
    nm = build_noise_model_from_calibration(cal)
    counts = AerSimulator(noise_model=nm.noise_model, method="stabilizer").run(
        tqc.transpiled_circuit, shots=128, seed_simulator=2026
    ).result().get_counts()
    recs = extract_round_records_from_counts(counts, profile, rounds=2, logical_basis="Z")
    assert sum(r["count"] for r in recs) == 128
    assert sum(r["count"] for r in recs if any(r["sZ_rounds"][0]) or any(r["sZ_rounds"][1])) > 0
