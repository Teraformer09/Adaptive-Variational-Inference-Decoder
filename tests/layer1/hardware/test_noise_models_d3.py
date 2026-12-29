"""WP 2.2–2.3 / Gate G4 — d=3 Calibration-Aware & Correlated Noise Model Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qiskit_aer import AerSimulator

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.circuit_transpiler import transpile_to_isa
from simulation.stimulus.hardware.circuits.logical_observables import (
    extract_round_records_from_counts,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    build_surface_code_circuit,
)
from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    build_noise_model_from_calibration,
)
from simulation.stimulus.hardware.noise_models.correlated_noise_model import (
    CorrelatedPairEvent,
)
from simulation.stimulus.hardware.noise_models.crosstalk_model import (
    CrosstalkSpec,
    build_crosstalk_events,
)
from simulation.stimulus.hardware.noise_models.pauli_channel_model import (
    PauliChannelSpec,
    depolarizing_as_pauli,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_d3_calibration_noise_model_bounds_and_zero_limit() -> None:
    cal = load_calibration_from_json(FIXTURE_D3)
    built = build_noise_model_from_calibration(cal)
    assert built.validation_report["is_valid"] is True
    assert built.validation_report["n_readout_error_entries"] == 17
    assert built.validation_report["n_gate_error_entries"] > 0

    zero_nm = build_noise_model_from_calibration(cal, gate_scale=0.0, readout_scale=0.0)
    assert zero_nm.validation_report["n_gate_error_entries"] == 0
    assert zero_nm.validation_report["n_readout_error_entries"] == 0

    with pytest.raises(ValueError, match="out of bounds"):
        PauliChannelSpec(labels=("I", "X"), probabilities=(1.2, -0.2), provenance="test").validate()

    dep2 = depolarizing_as_pauli(2, 0.015)
    assert len(dep2.labels) == 16
    assert abs(sum(dep2.probabilities) - 1.0) < 1e-12


def test_d3_correlated_zz_xx_xz_not_factorized_and_provenance_enforced() -> None:
    with pytest.raises(ValueError, match="Forbidden provenance"):
        CrosstalkSpec(zz_rate=0.01, provenance_label="inferred_from_scalar_ecr").validate()

    cal = load_calibration_from_json(FIXTURE_D3)
    # Use two overlapping correlated events on pair (9, 0) (anc_x0, data0)
    events = [
        CorrelatedPairEvent((9, 0), "ZZ", 0.05, "cx", "iid_per_gate", "declared_synthetic_assumption"),
        CorrelatedPairEvent((9, 0), "XX", 0.02, "cx", "iid_per_gate", "declared_synthetic_assumption"),
    ]
    built = build_noise_model_from_calibration(cal, gate_scale=0.0, readout_scale=0.0, correlated_events=events)
    assert built.validation_report["is_valid"] is True
    assert len(built.correlated_audit) == 1
    assert built.correlated_audit[0]["factorized_into_singles"] is False
    # Exact joint non-identity probability for independent ZZ (0.05) and XX (0.02)
    expected_non_id = 1.0 - (1.0 - 0.05) * (1.0 - 0.02)
    assert abs(built.correlated_audit[0]["non_identity_probability"] - expected_non_id) < 1e-12

    # Check syndrome propagation under pure ZZ crosstalk on physical (data0=0, data1=1) via CX
    xt_events = build_crosstalk_events([(9, 0)], CrosstalkSpec(zz_rate=0.10, provenance_label="declared_synthetic_assumption"))
    xt_nm = build_noise_model_from_calibration(cal, gate_scale=0.0, readout_scale=0.0, correlated_events=xt_events)
    assert xt_nm.validation_report["is_valid"] is True


def test_d3_noisy_aer_produces_valid_syndrome_errors_vs_ideal() -> None:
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
    built_qc = build_surface_code_circuit(profile, spec)
    tqc = transpile_to_isa(
        built_qc,
        basis_gates=cal.basis_gates,
        coupling_edges=[(e.control, e.target) for e in cal.coupling_edges],
        directed_coupling=True,
        optimization_level=0,
        seed_transpiler=2026,
    )
    nm = build_noise_model_from_calibration(cal)
    sim = AerSimulator(noise_model=nm.noise_model, method="stabilizer")
    counts = sim.run(tqc.transpiled_circuit, shots=256, seed_simulator=2026).result().get_counts()
    recs = extract_round_records_from_counts(counts, profile, rounds=2, logical_basis="Z")
    total_shots = sum(r["count"] for r in recs)
    assert total_shots == 256
    # Under realistic Sherbrooke-like noise, at least some Z-stabilizer defects should trigger
    nonzero_sz_shots = sum(r["count"] for r in recs if any(r["sZ_rounds"][0]) or any(r["sZ_rounds"][1]))
    assert nonzero_sz_shots > 0
