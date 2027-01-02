"""Phase 8 integration test (T64): Complete Layer 1 -> Layer 2 interface.

Also exercises simulation_orchestrator, circuit_reconfiguration_manager,
experiment_config_loader, experiment_seed_manager, and the four canonical
YAML default configs (simulator_defaults, pulse_backend, noise_defaults,
adaptation_defaults).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.normalisation.graph_normalizer import TypedGraphNormalizer
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import align_episode_observations
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.circuit_reconfiguration_manager import CircuitReconfigurationManager
from simulation.runtime.experiment_config_loader import load_validated_config
from simulation.runtime.experiment_seed_manager import ExperimentSeedManager
from simulation.runtime.simulation_orchestrator import simulate_v4_episode
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_complete_layer1_to_layer2_end_to_end():
    """Nominal Layer 1 episode feeds Layer 2 observation, estimator, and shadow bank without truth leakage."""
    profile = load_code_profile(3)
    ep = simulate_v4_episode(
        episode_id="t64_d3_corr",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=4101,
        rounds=3,
        shots=48,
        regime_label="R_ZZ",
        zz_mean_hz=1.8e5,
        active_k_edges=2,
        timesteps=12,
    )
    assert ep.double_counting_verified is True
    assert ep.pulse_mean_infidelity > 0.0
    assert ep.provenance["master_seed"] == 4101
    assert ep.provenance["logical_circuit_hash"] == ep.circuit_hash
    assert len(ep.provenance["derived_seeds"]) >= 3

    # Verify strict truth separation.
    assert "true_regime" not in ep.syndrome_inference_dict
    assert "true_params" not in ep.syndrome_inference_dict

    aligned = align_episode_observations(
        ep.syndrome_inference_dict,
        ep.control_summary_by_round,
        enable_control=True,
    )
    assert len(aligned) == 3
    for a in aligned:
        assert np.all(np.isfinite(a.syndrome_features))
        assert np.all(np.isfinite(a.control_features))
        assert a.used_mode == "joint_control_syndrome"

    graphs = [
        build_graph_observation(
            profile,
            ep.syndrome_inference_dict,
            ep.control_summary_by_round.get(r),
            round_index=r,
            enable_control=True,
        )
        for r in range(3)
    ]
    norm = TypedGraphNormalizer().fit(graphs)
    ng = norm.transform(graphs[0])
    assert np.all(np.isfinite(ng.node_features))
    assert np.all(np.isfinite(ng.edge_features))

    est = estimate_noise_parameters(aligned[-1], action_mode="a_P_pair_emphasis")
    assert est.used_control_context is True
    assert np.isfinite(est.p_single) and np.isfinite(est.p_pair)
    assert 0.0 <= est.p_single <= 0.5
    assert 0.0 <= est.p_pair <= 0.5
    assert np.isclose(sum(est.regime_probs.values()), 1.0, atol=1e-9)

    bank = ShadowBankManager(np.full(profile.n_data, 1024, dtype=np.int32))
    committed, active = propose_and_commit_weights(
        est, bank, profile.n_data, confidence=0.8, min_confidence=0.35, action_mode="a_P_pair_emphasis"
    )
    assert committed is True
    assert active.shape == (profile.n_data,)
    assert int(active.min()) >= -32768
    assert int(active.max()) <= 32767

    # Missing control falls back gracefully to syndrome-only mode.
    fallback = align_episode_observations(ep.syndrome_inference_dict, None, enable_control=True)
    assert all(f.used_mode == "syndrome_only_fallback" and f.control_valid == 0.0 for f in fallback)

    # Deterministic replay with identical master_seed produces identical circuit hash & syndrome dict.
    ep2 = simulate_v4_episode(
        episode_id="t64_d3_corr",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=4101,
        rounds=3,
        shots=48,
        regime_label="R_ZZ",
        zz_mean_hz=1.8e5,
        active_k_edges=2,
        timesteps=12,
    )
    assert ep2.circuit_hash == ep.circuit_hash
    assert ep2.pulse_mean_infidelity == pytest.approx(ep.pulse_mean_infidelity, abs=1e-12)
    assert ep2.syndrome_inference_dict == ep.syndrome_inference_dict


def test_orchestrator_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Unsupported code distance"):
        simulate_v4_episode(episode_id="bad_d", distance=7, calibration_json=CAL_D3)
    with pytest.raises(ValueError, match="rounds must be >= 1"):
        simulate_v4_episode(episode_id="bad_r", distance=3, calibration_json=CAL_D3, rounds=0)
    with pytest.raises(ValueError, match="gate_scale must be finite and >= 0"):
        simulate_v4_episode(episode_id="bad_g", distance=3, calibration_json=CAL_D3, gate_scale=-0.1)


def test_circuit_reconfiguration_manager_boundary_and_audit():
    mgr = CircuitReconfigurationManager()
    cfg_ok = DynamicCircuitConfig(
        config_id="cfg_ok",
        config_version="v4.0",
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    built = mgr.reconfigure(cfg_ok, safe_boundary=True)
    assert built.logical_circuit_hash

    with pytest.raises(RuntimeError, match="not at safe boundary"):
        mgr.reconfigure(cfg_ok, safe_boundary=False)

    bad_cfg = DynamicCircuitConfig(
        config_id="cfg_bad",
        config_version="v4.0",
        distance=7,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    with pytest.raises(Exception):
        mgr.reconfigure(bad_cfg, safe_boundary=True)

    summary = mgr.audit_summary()
    assert summary["total_requests"] == 3
    assert summary["accepted"] == 1
    assert summary["rejected"] == 2
    assert mgr.active_config == cfg_ok


def test_seed_manager_independence_and_paired_crn():
    sm1 = ExperimentSeedManager(2026)
    sm2 = sm1.fork_paired()
    assert sm1.derive("noise_single_qubit", 0) == sm2.derive("noise_single_qubit", 0)
    assert sm1.derive("noise_single_qubit", 0) != sm1.derive("noise_single_qubit", 1)
    assert sm1.derive("noise_single_qubit", 0) != sm1.derive("ar1_couplings", 0)
    draws_a = sm1.rng("stream_a", 0).normal(size=16)
    draws_b = sm2.rng("stream_a", 0).normal(size=16)
    assert np.array_equal(draws_a, draws_b)
    assert "stream_a:0" in sm1.recorded_seeds()
    with pytest.raises(ValueError, match="non-empty"):
        sm1.derive("  ")
    with pytest.raises(ValueError, match="non-negative"):
        sm1.derive("ok", -1)


def test_canonical_yaml_configs_load_immutable_and_reject_bad_configs(tmp_path: Path):
    for rel in (
        "configs/simulator_defaults.yaml",
        "configs/pulse_backend.yaml",
        "configs/noise_defaults.yaml",
        "configs/adaptation_defaults.yaml",
    ):
        loaded = load_validated_config(REPO_ROOT / rel)
        assert loaded.schema_version == "1.0.0"
        assert len(loaded.content_sha256) == 64
        with pytest.raises(TypeError):
            loaded.data["schema_version"] = "9.9.9"  # type: ignore[index]

    bad_ver = tmp_path / "bad_ver.yaml"
    bad_ver.write_text('schema_version: "9.9.9"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        load_validated_config(bad_ver)

    bad_contra = tmp_path / "bad_contra.yaml"
    bad_contra.write_text(
        'schema_version: "1.0.0"\nsimulation_only: true\nibm_runtime_enabled: true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Contradictory config"):
        load_validated_config(bad_contra)

    bad_rho = tmp_path / "bad_rho.yaml"
    bad_rho.write_text('schema_version: "1.0.0"\nar1_rho: 1.05\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ar1_rho"):
        load_validated_config(bad_rho)
