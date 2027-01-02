"""Phase 9 system test (T93): Matched-seed comparison of syndrome-only vs control-informed adaptation."""

from __future__ import annotations

from experiments.runners.run_ablation_suite import run_v4_ablation

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_control_informed_adaptation_ablation_matched_seeds():
    res = run_v4_ablation(
        distance=3,
        calibration_json=CAL_D3,
        train_seeds=(9301,),
        eval_seeds=(9302, 9303),
        rounds=2,
        shots=32,
    )
    assert res["distance"] == 3
    assert res["n_eval_independent_seeds"] == 2
    assert res["n_eval_episodes"] == 6
    for key in (
        "estimator_syndrome_only_attribution",
        "estimator_control_informed_attribution",
        "q_learning_syndrome_only_attribution",
        "q_learning_control_informed_attribution",
        "r2d2_syndrome_only_attribution",
        "r2d2_control_informed_attribution",
    ):
        assert 0.0 <= res[key]["accuracy"] <= 1.0
    for mkey in ("static_baseline", "adaptive_syndrome_only", "adaptive_control_informed"):
        assert 0.0 <= res["decoder_z_ler_means"][mkey] <= 1.0
