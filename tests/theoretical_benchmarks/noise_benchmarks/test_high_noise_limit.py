"""Phase 8 theoretical benchmark (T74): High-noise limit, CPTP validity & safe fallback."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from simulation.runtime.simulation_orchestrator import simulate_v4_episode
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair
from simulation.stimulus.hardware.pulse_physics.coherent_error_model import pauli_twirl_channel_2q

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_high_noise_limit_preserves_cptp_stability_and_bounded_fallback():
    """Severe valid noise keeps twirled channel CPTP, estimator finite, and Q7.8 weights safely bounded."""
    steps = 24
    zz_series = np.full(steps, 1.2e6, dtype=np.float64)
    xx_series = np.full(steps, 3.0e5, dtype=np.float64)
    xz_series = np.full(steps, 2.0e5, dtype=np.float64)
    ev = execute_time_varying_pulse_pair(
        (0, 1),
        zz_hz_series=zz_series,
        xx_hz_series=xx_series,
        xz_hz_series=xz_series,
        timesteps=steps,
    )
    probs = np.asarray(ev.error_summary["twirled_pauli_probabilities"], dtype=np.float64)
    assert np.all(probs >= -1e-12)
    np.testing.assert_allclose(float(np.sum(probs)), 1.0, atol=1e-9)
    assert 0.0 <= float(ev.error_summary["average_gate_infidelity"]) <= 1.0

    ep = simulate_v4_episode(
        episode_id="t74_high_noise",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=7401,
        rounds=3,
        shots=64,
        regime_label="R_B",
        gate_scale=8.0,
        readout_scale=6.0,
        zz_mean_hz=8.0e5,
        xx_mean_hz=2.0e5,
        xz_mean_hz=1.0e5,
        drive_scale=1.25,
        active_k_edges=4,
        timesteps=16,
    )
    assert ep.double_counting_verified is True

    aligned = align_episode_observations(
        ep.syndrome_inference_dict,
        ep.control_summary_by_round,
        enable_control=True,
    )
    for a in aligned:
        assert np.all(np.isfinite(a.syndrome_features))
        assert np.all(np.isfinite(a.control_features))

    est = estimate_noise_parameters(aligned[-1], action_mode="a_B_burst_response")
    assert np.isfinite(est.p_single)
    assert np.isfinite(est.p_pair)
    assert 0.0 <= est.p_single <= 0.5
    assert 0.0 <= est.p_pair <= 0.5
    assert np.isclose(sum(est.regime_probs.values()), 1.0, atol=1e-9)

    # Low-confidence candidate must be rejected safely, preserving previous active bank.
    init_weights = np.full(9, 1024, dtype=np.int32)
    bank = ShadowBankManager(init_weights)
    committed_low, active_low = propose_and_commit_weights(
        est, bank, 9, confidence=0.10, min_confidence=0.35, action_mode="a_B_burst_response"
    )
    assert committed_low is False
    assert np.array_equal(active_low, init_weights)

    # Valid high-confidence update stays bounded in Q7.8 range.
    committed_hi, active_hi = propose_and_commit_weights(
        est, bank, 9, confidence=0.90, min_confidence=0.35, action_mode="a_B_burst_response"
    )
    assert committed_hi is True
    assert np.all(np.isfinite(active_hi))
    assert int(active_hi.min()) >= -32768
    assert int(active_hi.max()) <= 32767

    # Exact Pauli twirl normalization for extreme coherent rotation angles.
    theta = np.pi * 0.99
    c, s = np.cos(theta), np.sin(theta)
    u_extreme = c * np.eye(4, dtype=np.complex128) - 1j * s * np.diag([1, -1, -1, 1])
    _, twirl_p = pauli_twirl_channel_2q(u_extreme)
    assert np.all(np.asarray(twirl_p) >= -1e-12)
    np.testing.assert_allclose(float(np.sum(twirl_p)), 1.0, atol=1e-9)
