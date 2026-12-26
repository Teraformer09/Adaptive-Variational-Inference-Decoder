# AVID-DQ Empirical Model-Selection Evidence Matrix

Generated strictly post-evidence (`predetermined_models_allowed = false`).

| Constraint Dimension | Measured Empirical Evidence | Statistical Model-Complexity Implication |
| :--- | :--- | :--- |
| **Feature Multicollinearity & Shrinkage** | Obs-82 algebraic rank=69/82, entropy r_eff=20.18, PR=12.28; sample cond=1.15e+15 vs LW cond=9482.60. | Raw unregularized linear/quadratic expansions over 82-D features are ill-conditioned; supportable model classes require L2/shrinkage regularization, ~16-24 dim bottlenecking, or scale-invariant tree/kernel splits. |
| **Effective Sample Size & Capacity Budget** | 96 independent trajectories (1536 epochs); epoch Kish ESS=118.5/1536 (ICC=0.798), nested CV min RMSE at L2 lambdas=[100.0, 100.0, 100.0, 100.0]. | High-capacity unregularized models risk trajectory overfitting; effective DoF should remain well below ~150-300 effective observations. |
| **Cross-Basis Dependency & Syndrome Ambiguity** | H(L|S) in correlated scenario=0.230 bits; ambiguous fraction=0.082. | Single-shot static decoders hit an irreducible conditional-entropy floor at tied syndromes; predictors require windowed context or calibration/posterior inputs. |
| **Non-Stationarity, Abrupt Bursts & Drift Timescales** | Burst lag-1 ACF=0.574, Drifting lag-1 ACF=0.438, LOSO max RMSE=0.02394. | Stationary i.i.d. assumptions fail under burst and drift; candidate suites should benchmark memoryless vs state-space/sequence vs regularized tabular baselines under LOSO CV. |
| **Structural vs Practical Parameter Identifiability** | 16-state structural rank=9/21 vs 32-state=13/21; unreg FIM cond=7.37e+16; Raue profile likelihood confirms residual gauge orbits. | Any candidate consuming 21-D parameters must use regularized/precision-weighted coordinates rather than treating unregularized MLE coords as orthogonal. |

## Derived Architectural Property Classes (Post-Evidence)

| Candidate Property Class | Required Architectural Property | Evidence Anchor |
| :--- | :--- | :--- |
| Regularized Linear / Ridge Bottleneck Baseline | L2 shrinkage + dimensionality compression <=24 | `DOF-01/04 & COV-10` |
| Calibrated Gradient-Boosted / Tree Ensemble | Scale-invariant piecewise splits for non-linear pair crosstalk | `COV-01/04 & held-out CORR` |
| Low-Capacity Gated / State-Space Sequence Filter | Sliding causal state memory across drift/burst epochs | `TMP-01/05/06 & LOSO CV` |
| Uncertainty-Weighted Bayesian/MAP Hybrid Predictor | Incorporates 21-D Laplace precision & ambiguity flags | `PAR-03/07 & LAB-04/08` |
