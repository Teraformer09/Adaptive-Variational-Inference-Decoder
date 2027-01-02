"""Phase 9 system test (T90): Noise-regime transitions (stationary/drift/burst/recovery)."""

from __future__ import annotations

from experiments.runners.run_noise_regime_experiment import run_noise_regime_episodes


def test_noise_regime_transitions_emit_all_regimes_without_double_counting():
    eps = run_noise_regime_episodes(
        distance=3,
        calibration_json="datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json",
        seeds=(9001,),
        rounds=2,
        shots=32,
    )
    assert len(eps) == 3
    regimes = [ep.regime_label for ep in eps]
    assert regimes == ["R_S", "R_P", "R_B"]
    assert all(ep.double_counting_verified for ep in eps)
    assert eps[0].pulse_mean_infidelity == 0.0
    assert eps[1].pulse_mean_infidelity > 0.0
    assert eps[2].pulse_mean_infidelity > 0.0
