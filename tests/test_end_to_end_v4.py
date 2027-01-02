"""V4 End-to-End Integration Test (E0 replay + truth isolation + Layer 2 + BP)."""

from simulation.runtime.simulation_orchestrator import simulate_v4_episode


def test_end_to_end_v4_d3_deterministic_replay_and_truth_isolation() -> None:
    kwargs = dict(
        episode_id="e2e_v4_d3",
        distance=3,
        calibration_json="datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json",
        master_seed=2026,
        rounds=2,
        shots=32,
        regime_label="R_P",
        zz_mean_hz=1.8e5,
        xx_mean_hz=3.0e4,
        xz_mean_hz=1.5e4,
        timesteps=16,
    )
    ep1 = simulate_v4_episode(**kwargs)
    ep2 = simulate_v4_episode(**kwargs)
    assert ep1.circuit_hash == ep2.circuit_hash
    assert ep1.syndrome_inference_dict["trajectory_hash"] == ep2.syndrome_inference_dict["trajectory_hash"]
    assert ep1.double_counting_verified is True
    assert ep1.pulse_mean_infidelity > 0.0
    assert "true_regime" not in ep1.syndrome_inference_dict
    assert "logical_outcomes" not in ep1.syndrome_inference_dict
