# WP1 Report: Dataset Structural Profile & Statistical Covariance

- **Dataset Version:** `avid-dq-v2.0.0` | **Git Commit:** `801e23d02fdc10afd026da965e9505f6603cc2fd`
- **Total Shot Records:** `393216` across `96` trajectories (`1536` epochs)
- **Obs-82 Conditioning:** Sample `cond = 1.15e+15`, Ledoit-Wolf shrinkage `rho = 0.0039` reduces `cond` to `9482.60` [R1].
- **Parameter Rank & RMSE:** Jacobian rank `= 9/21`, mean estimator RMSE `= 0.00907`.
- **Causal Caveat:** Nonzero cross-basis `X/Z` phi/MI reflects shared temporal/readout gating and does not prove physical `X/Z` qubit crosstalk.

## Generated Artifacts
- Matrices: `results/pearson_corr_matrix.csv`, `spearman_corr_matrix.csv`, `kendall_corr_matrix.csv`, `mutual_information_matrix.csv`, `covariance_matrix.csv`, `partial_corr_matrix.csv`, `ledoit_wolf_cov.csv`, `eigen_spectrum.csv`, `vif_summary.csv`
- Temporal & Parameters: `results/temporal_acf_pacf.csv`, `temporal_ccf_xz.csv`, `parameter_diagnostics.csv`, `fisher_information_summary.json`
- Plots: 7 high-resolution (`300 DPI`) PNG figures in `plots/`
