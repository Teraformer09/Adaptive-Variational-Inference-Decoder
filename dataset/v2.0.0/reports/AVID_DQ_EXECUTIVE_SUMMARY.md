# AVID-DQ Executive Summary

- **Dataset Version:** `avid-dq-v2.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git SHA:** `801e23d02fdc10afd026da965e9505f6603cc2fd` | **Execution Environment:** `gcs_cloud_shell`
- **Dataset Size:** `96` independent trajectories x `4096` QEC rounds = `393216` shot records (`1536` epoch windows)
- **Legacy Reconciliation:** `datasets/avid_dq_v1` (`96` trajectories) is strictly separate from legacy `datasets/seven_stage_v1` (`13` trajectories).
- **Data Integrity (`DQ-01..10`):** Zero ground-truth leakage=`True`, 100% syndrome ordering=`True`, 100% stabilizer equivalence=`True`, seed reproducibility=`True`, zero partition overlap=`True`.
- **Conditioning & Rank:** Obs-82 sample condition number `1.15e+15` -> Ledoit-Wolf shrinkage (`rho=0.0039`) reduces `cond` to `9482.60`; Obs-82 effective rank `r_eff=20.18` / `PR=12.28`.
- **Separated ESS & Power:** Kish clustering ESS `= 118.5` epochs; Geyer autocorrelation ESS `= 1170.2` epochs; Cohen overall MDE (`90%` power) `= 1.7365%`.
- **Identifiability Boundary:** 16-state structural rank `9/21` vs 32-state calibration rank `13/21`.
- **WP4 External Validation (`Bauxitiego/surface-code-syndromes`):** Evaluated `130` Sycamore experiments (`1,300,000` test shots + `325,000` sampled train shots) against `393,216` AVID-DQ shots — `T1` 16-state JSD `0.02983-0.07475` bits; `T2` `|Phi|` cosine `0.5486-0.5692`, CompatVec-12 `MMD^2 = 1.5380-1.7115`; `T4` `d=3 Z` `avid_eb` `40.247%` vs `PyMatching` `28.470%`; `T5` transfer `AVID->Google d=3` `39.755%`, `Google d=3->AVID` `48.417%`.
- **WP5 Six-Model Ablation (`4 Supervised + 2 RL`):** Google `d=3` 2-fold center-grouped (`52,000` OOF shots): best supervised `gnn` LER `= 39.894%` (vs `PyMatching` `28.504%`, `Correlated-Matching` `26.804%`); AVID-DQ `32`-trajectory closed-loop control (`131,072` rounds): `static` `8.747%`, `dqn_trained` `8.747%`, `r2d2_trained` `8.747%`, `r2d2_v2_frozen_82d` `8.660%`.
