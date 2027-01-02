"""T58 — Integration: injected faults -> spacetime syndrome response & hidden-label isolation."""

from pathlib import Path
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

REPO_ROOT = Path(__file__).resolve().parents[2]
CAL3 = str(REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json")


def test_noise_to_syndrome_isolates_ground_truth() -> None:
    ep = simulate_v4_episode(episode_id="n2s_d3", distance=3, calibration_json=CAL3, master_seed=2027, rounds=2, shots=32, zz_mean_hz=2.0e5, timesteps=12)
    syn = ep.syndrome_inference_dict
    assert "true_regime" not in syn
    assert "logical_outcomes" not in syn
    assert "true_params" not in syn
    assert ep.truth_eval_only["true_regime"] == "R_S"
