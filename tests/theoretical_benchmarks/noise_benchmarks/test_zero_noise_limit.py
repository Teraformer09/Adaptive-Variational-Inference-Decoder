"""T73 — Theoretical benchmark: zero-noise limit yields exact zero syndrome defects."""

from pathlib import Path
import numpy as np

from simulation.runtime.simulation_orchestrator import simulate_v4_episode

REPO_ROOT = Path(__file__).resolve().parents[3]
CAL3 = str(REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json")


def test_zero_noise_limit_exact_zero_defects() -> None:
    ep = simulate_v4_episode(
        episode_id="z0", distance=3, calibration_json=CAL3,
        master_seed=2027, rounds=3, shots=32, gate_scale=0.0, readout_scale=0.0, zz_mean_hz=0.0,
    )
    assert np.sum(np.asarray(ep.syndrome_inference_dict["dZ"])[:, 1:, :]) == 0
    assert np.sum(np.asarray(ep.syndrome_inference_dict["dX"])[:, 1:, :]) == 0
    assert sum(ep.truth_eval_only["logical_outcomes"]) == 0
