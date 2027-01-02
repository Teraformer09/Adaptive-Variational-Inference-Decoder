"""Phase 9 system test (T91): Single-qubit aliasing vs joint control+syndrome attribution."""

from __future__ import annotations

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_single_qubit_aliasing_control_disambiguates_pair_signal():
    """Control telemetry modifies estimator pair/single split cleanly while syndrome-only ignores control."""
    ep_pair = simulate_v4_episode(
        episode_id="t91_pair",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=9101,
        rounds=3,
        shots=64,
        regime_label="R_P",
        gate_scale=0.5,
        zz_mean_hz=2.5e5,
        drive_scale=1.35,
        active_k_edges=4,
        timesteps=12,
    )
    al_syn = align_episode_observations(ep_pair.syndrome_inference_dict, ep_pair.control_summary_by_round, enable_control=False)
    al_ctrl = align_episode_observations(ep_pair.syndrome_inference_dict, ep_pair.control_summary_by_round, enable_control=True)

    est_syn = estimate_noise_parameters(al_syn[-1])
    est_ctrl = estimate_noise_parameters(al_ctrl[-1])
    assert est_syn.used_control_context is False
    assert est_ctrl.used_control_context is True
    assert est_ctrl.regime_probs["R_P"] != est_syn.regime_probs["R_P"]
