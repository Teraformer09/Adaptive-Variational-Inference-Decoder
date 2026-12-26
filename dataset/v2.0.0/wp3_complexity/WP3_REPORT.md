# WP3 Report: Hierarchical Variance, Identifiability, Effective DoF & Evidence Matrix

- **Dataset Version:** `avid-dq-v2.0.0` | **Git Commit:** `801e23d02fdc10afd026da965e9505f6603cc2fd`
- **Predetermined Models Allowed:** `False`
- **Variance & ICC ([R19]):** Epoch `ICC(1) = 0.7977`, Shot `ICC(1) = 0.01822`.
- **Identifiability ([R15], [R16]):** `16-state` rank=`9/21`, `32-state` rank=`13/21`, unregularized FIM `cond=7.37e+16` -> regularized `cond=1474.09`.
- **Effective DoF ([R17], [R18]):** Obs-82 algebraic rank=`69/82`, entropy `r_eff=20.18`, participation ratio `r_PR=12.28`.

## Generated Artifacts
- Tables: `results/variance_decomposition.csv`, `regime_drift_and_cv.csv`, `parameter_sensitivity_fim.csv`, `identifiability_diagnostics.csv`, `profile_likelihood_scans.csv`, `effective_dof_summary.csv`, `learning_curve.csv`, `evidence_matrix.csv`
- Plots: 6 high-resolution (`300 DPI`) PNG figures in `plots/`
