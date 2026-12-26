# AVID-DQ Protocol, Academic References & Methodological Corrections

## 1. Objective & Governance
The objective of **AVID-DQ** is to deliver one consolidated statistical evidence archive characterizing the pure Layer-1 collected **AVID-DQ (`avid_dq_v1`)** syndrome-to-correction dataset, establishing its quality and statistical limitations, and producing a quantitative **model-selection evidence matrix** across three independent work packages (**WP1 Covariance**, **WP2 Dataset Benchmarking**, **WP3 Variance, Identifiability, DoF & Complexity**). **Predetermined candidate model lists are strictly prohibited (`predetermined_models_allowed = false`);** candidate families are constrained purely from empirical WP1–WP3 findings.

### Dataset Reconciliation
- `datasets/seven_stage_v1`: Legacy `13`-trajectory V1 stimulus fixture retained untouched for legacy compatibility.
- `datasets/avid_dq_v1` & `dataset/main/`: Newly collected `96`-trajectory (`24` per scenario x `4,096` rounds = `393,216` shots; `1,536` epochs) pure Layer-1 dataset (`train=48`, `val=16`, `test=32`). These datasets are **strictly separate** and are never pooled.

## 2. Work Package Structure & Academic Reference Mapping

### WP1 - Statistical Covariance & Dependency Analysis

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| Covariance estimation | Ledoit & Wolf (2004) [R1] | High-dimensional 82-D feature shrinkage & conditioning |
| Correlation and partial correlation | Baba, Shibata & Sibuya (2004) [R5] | Precision-matrix conditional dependence diagnostics |
| Mutual information | Kraskov, Stogbauer & Grassberger (2004) [R2] | Continuous nonlinear dependency estimation (`Obs-82`, time lags) |
| PCA and eigenvalue decomposition | Jolliffe & Cadima (2016) [R3] | Dominant feature covariance directions & spectrum |
| Multicollinearity / VIF | O'Brien (2007) [R4] | Feature & parameter redundancy diagnostics |
| Temporal autocorrelation | Ljung & Box (1978) [R6] | Serial residual autocorrelation (`TMP-04`) |
| Change-point detection | Killick, Fearnhead & Eckley (2012) [R7] | Abrupt noise-regime transitions (`TMP-05`) |
| Stationarity | Kwiatkowski et al. (1992) [R8] | Level/trend-stationarity diagnostics (`TMP-06`) |
| Fisher Information | Rothenberg (1971) [R15] | 21-D noise-parameter local identifiability |

### WP2 - Dataset Benchmarking & Quality Assessment

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| KS two-sample test | Smirnov (1948) | Univariate continuous feature distribution comparison |
| Wasserstein distance | Villani (2009) | Earth-mover distributional shift metric (`DB-02`) |
| Jensen-Shannon divergence | Lin (1991) [R11] | Discrete 16-state syndrome divergence (`DB-03`) |
| Maximum Mean Discrepancy | Gretton et al. (2012) [R9] | Multivariate two-sample kernel test over trajectories (`DB-04`) |
| Energy distance | Szekely & Rizzo (2013) [R10] | Multivariate distance statistic (`DB-05`) |
| Shannon & conditional entropy | Shannon (1948) [R12] | Syndrome entropy & irreducible `H(L | S)` ambiguity (`LAB-03/04`) |
| Bootstrap uncertainty | Efron (1979) [R13] | Trajectory-level confidence intervals (`DB-08`) |
| Multiple-testing correction | Holm (1979) [R14] | Family-wise error control across partition comparisons |
| Dataset leakage and validation | Kaufman et al. (2012) [R23] | Physical separation of truth targets from inference inputs (`DQ-07`) |
| Data partitioning | Roberts et al. (2017) [R22] | Dependent-observation separation & LOSO CV |

### WP3 - Variance, Parameter Dependency, DoF & Complexity Constraints

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| Variance decomposition / ICC | Shrout & Fleiss (1979) [R19] | Between- vs within-trajectory hierarchical variance (`VAR`) |
| Parameter identifiability | Rothenberg (1971) [R15] | Local FIM nonsingularity & rank analysis (`PAR-03/05`) |
| Profile likelihood | Raue et al. (2009) [R16] | Practical identifiability slices along weak directions (`PAR-07`) |
| Generalized degrees of freedom | Ye (1998) [R17] | Regularized estimator effective flexibility (`DOF-04`) |
| Effective rank | Roy & Vetterli (2007) [R18] | Entropy effective rank vs participation ratio (`DOF-02`) |
| Effective sample size | Kish (1965) [R25]; Geyer (1992) [R26] | Clustering design-effect vs autocorrelation ESS |
| Power analysis | Cohen (1988) [R24] | Minimal detectable effects under trajectory sample size |
| Nested CV | Varma & Simon (2006) [R20] | Regularization selection bias prevention |
| Selection bias & generalization | Cawley & Talbot (2010) [R21] | Overfitting bounds during model complexity selection |

## 3. Three Mandatory Methodological Protocol Corrections
1. **Effective Sample Size Distinction:** Kish's design effect (`DEFF = 1 + (m - 1) * ICC`, [R25]) measures intra-trajectory clustering efficiency, whereas Geyer's integrated autocorrelation time ([R26]) measures serial correlation within trajectories. Both are computed and reported separately.
2. **Structural vs. Practical Identifiability:** Rothenberg's FIM rank criterion ([R15]) evaluates only local identifiability; Raue et al.'s profile likelihood ([R16]) is paired with it to verify finite confidence bounds and diagnose residual gauge orbits.
3. **Separated Cross-Validation Scopes:** Grouped Trajectory CV, Nested CV ([R20], [R21]), and Leave-One-Scenario-Out (LOSO, [R22]) answer distinct generalization questions and are never pooled into a single scalar average.

## 4. Consolidated Bibliography

### A. Covariance, Correlation and Dimensionality
- **[R1]** Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365-411. DOI: `https://doi.org/10.1016/S0047-259X(03)00096-4`
- **[R2]** Kraskov, A., Stogbauer, H., & Grassberger, P. (2004). *Estimating mutual information.* Physical Review E, 69, 066138. DOI: `https://doi.org/10.1103/PhysRevE.69.066138`
- **[R3]** Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: A review and recent developments.* Philosophical Transactions of the Royal Society A, 374, 20150202. DOI: `https://doi.org/10.1098/rsta.2015.0202`
- **[R4]** O'Brien, R. M. (2007). *A caution regarding rules of thumb for variance inflation factors.* Quality & Quantity, 41, 673-690. DOI: `https://doi.org/10.1007/s11135-006-9018-6`
- **[R5]** Baba, K., Shibata, R., & Sibuya, M. (2004). *Partial correlation and conditional correlation as measures of conditional independence.* Australian & New Zealand Journal of Statistics, 46(4), 657-664. DOI: `https://doi.org/10.1111/j.1467-842X.2004.00360.x`

### B. Temporal Statistics and Distribution Benchmarking
- **[R6]** Ljung, G. M., & Box, G. E. P. (1978). *On a measure of lack of fit in time series models.* Biometrika, 65(2), 297-303. DOI: `https://doi.org/10.1093/biomet/65.2.297`
- **[R7]** Killick, R., Fearnhead, P., & Eckley, I. A. (2012). *Optimal detection of changepoints with a linear computational cost.* Journal of the American Statistical Association, 107(500), 1590-1598. DOI: `https://doi.org/10.1080/01621459.2012.737745`
- **[R8]** Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). *Testing the null hypothesis of stationarity against the alternative of a unit root.* Journal of Econometrics, 54, 159-178. DOI: `https://doi.org/10.1016/0304-4076(92)90104-Y`
- **[R9]** Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B., & Smola, A. (2012). *A kernel two-sample test.* Journal of Machine Learning Research, 13, 723-773. URL: `https://jmlr.csail.mit.edu/papers/v13/gretton12a.html`
- **[R10]** Szekely, G. J., & Rizzo, M. L. (2013). *Energy statistics: A class of statistics based on distances.* Journal of Statistical Planning and Inference, 143(8), 1249-1272. DOI: `https://doi.org/10.1016/j.jspi.2013.03.018`
- **[R11]** Lin, J. (1991). *Divergence measures based on the Shannon entropy.* IEEE Transactions on Information Theory, 37(1), 145-151. DOI: `https://doi.org/10.1109/18.61115`

### C. Entropy, Uncertainty and Statistical Estimation
- **[R12]** Shannon, C. E. (1948). *A mathematical theory of communication.* Bell System Technical Journal, 27, 379-423 and 623-656. DOI: `https://doi.org/10.1002/j.1538-7305.1948.tb01338.x`
- **[R13]** Efron, B. (1979). *Bootstrap methods: Another look at the jackknife.* The Annals of Statistics, 7(1), 1-26. DOI: `https://doi.org/10.1214/aos/1176344552`
- **[R14]** Holm, S. (1979). *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 6(2), 65-70. URL: `https://www.jstor.org/stable/4615733`

### D. Parameter Identifiability and Degrees of Freedom
- **[R15]** Rothenberg, T. J. (1971). *Identification in parametric models.* Econometrica, 39(3), 577-591. URL: `https://pages.stern.nyu.edu/~dbackus/Identification/id/Rothenberg_id_Econometrica_71.pdf`
- **[R16]** Raue, A., Kreutz, C., Maiwald, T., et al. (2009). *Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood.* Bioinformatics, 25(15), 1923-1929. DOI: `https://doi.org/10.1093/bioinformatics/btp358`
- **[R17]** Ye, J. (1998). *On measuring and correcting the effects of data mining and model selection.* Journal of the American Statistical Association, 93(441), 120-131. DOI: `https://doi.org/10.1080/01621459.1998.10474094`
- **[R18]** Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* European Signal Processing Conference (EUSIPCO). URL: `https://infoscience.epfl.ch/`

### E. Validation, Leakage and Sample Sufficiency
- **[R19]** Shrout, P. E., & Fleiss, J. L. (1979). *Intraclass correlations: Uses in assessing rater reliability.* Psychological Bulletin, 86(2), 420-428. DOI: `https://doi.org/10.1037/0033-2909.86.2.420`
- **[R20]** Varma, S., & Simon, R. (2006). *Bias in error estimation when using cross-validation for model selection.* BMC Bioinformatics, 7, 91. DOI: `https://doi.org/10.1186/1471-2105-7-91`
- **[R21]** Cawley, G. C., & Talbot, N. L. C. (2010). *On over-fitting in model selection and subsequent selection bias in performance evaluation.* Journal of Machine Learning Research, 11, 2079-2107. URL: `https://www.jmlr.org/papers/v11/cawley10a.html`
- **[R22]** Roberts, D. R., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography, 40(8), 913-929. DOI: `https://doi.org/10.1111/ecog.02881`
- **[R23]** Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). *Leakage in data mining: Formulation, detection, and avoidance.* ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15. DOI: `https://doi.org/10.1145/2382577.2382579`
- **[R24]** Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates. URL: `https://www.routledge.com/Statistical-Power-Analysis-for-the-Behavioral-Sciences/Cohen/p/book/9780805802832`
- **[R25]** Kish, L. (1965). *Survey Sampling.* John Wiley & Sons. URL: `https://onlinelibrary.wiley.com/doi/book/10.1002/9781118493826`
- **[R26]** Geyer, C. J. (1992). *Practical Markov chain Monte Carlo.* Statistical Science, 7(4), 473-483. DOI: `https://doi.org/10.1214/ss/1177011137`
