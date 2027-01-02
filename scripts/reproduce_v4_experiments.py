"""Reproduce AVID V4 d=3 and d=5 ablation suites and write JSON reports."""

from experiments.runners.run_ablation_suite import run_v4_ablation, write_v4_ablation_report


def main() -> None:
    for d, cal, out in [
        (3, "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json", "reports/v4/v4_ablation_d3.json"),
        (5, "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json", "reports/v4/v4_ablation_d5.json"),
    ]:
        res = run_v4_ablation(distance=d, calibration_json=cal, train_seeds=(2026, 2027), eval_seeds=(3026, 3027, 3028), rounds=3, shots=64)
        sha = write_v4_ablation_report(out, res)
        print(
            f"d={d} sha={sha[:12]}... | "
            f"est(syn)={res['estimator_syndrome_only_attribution']['accuracy']:.3f} vs est(ctrl)={res['estimator_control_informed_attribution']['accuracy']:.3f} | "
            f"QL(syn)={res['q_learning_syndrome_only_attribution']['accuracy']:.3f} vs QL(ctrl)={res['q_learning_control_informed_attribution']['accuracy']:.3f} | "
            f"R2D2(syn)={res['r2d2_syndrome_only_attribution']['accuracy']:.3f} vs R2D2(ctrl)={res['r2d2_control_informed_attribution']['accuracy']:.3f} | "
            f"Z-LER static={res['decoder_z_ler_means']['static_baseline']:.4f} syn={res['decoder_z_ler_means']['adaptive_syndrome_only']:.4f} ctrl={res['decoder_z_ler_means']['adaptive_control_informed']:.4f}"
        )


if __name__ == "__main__":
    main()
