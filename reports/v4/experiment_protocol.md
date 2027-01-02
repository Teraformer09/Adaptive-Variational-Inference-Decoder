# AVID V4 Experiment Protocol (Smoke Campaign)

- **Execution class:** `hardware-informed simulation` (`qiskit-aer 0.18.4` stabilizer + `scipy` midpoint unitary ODE)
- **Regimes:** `R_S` (stationary single-qubit), `R_P` (sparse AR(1) `ZZ`/`XX`/`XZ` crosstalk), `R_B` (burst + high crosstalk)
- **Splits:** Train seeds `(2026, 2027)` (`6` episodes/distance); held-out eval seeds `(3026, 3027, 3028)` (`9` episodes/distance, `64` shots/episode, `rounds=3`)
- **Seed independence:** SHA-256 stream derivation via `ExperimentSeedManager` (prevents Qiskit Aer 0.18.4 consecutive-seed shot overlap)
- **Ground-truth isolation:** `GroundTruthRecorder` is inaccessible to Layer 2 online estimators and policies; offline rewards use regime labels solely during training.
- **Baselines:** Static uniform (`p=0.01`), syndrome-only vs. control-informed estimator, tabular Q-learning (`S_t` vs. `(S_t, Z_t)`), R2D2 recurrent graph agent (syndrome-only vs. control-informed).
- **Reproduction command:** `PYTHONPATH=. python scripts/reproduce_v4_experiments.py`

---

## AVID V4.1 Pre-Registered Matched Modes A–E Protocol

- **Execution host:** Google Cloud Shell (`x86_64`, Python 3.12, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`).
- **Execution class:** `hardware-informed simulation` (`qiskit-aer` stabilizer + `scipy` midpoint unitary ODE; no IBM Runtime; `d=5` software-only).
- **Regimes per seed:** `R_S` (stationary single-qubit), `R_P` (sparse AR(1) `ZZ`/`XX`/`XZ` crosstalk), `R_B` (burst + high crosstalk).
- **Experimental unit:** Independent master seed (`train_seeds = 2026..2029`, `eval_seeds = 4026..4045`, **`N = 20` independent eval seeds**, `60` episodes/distance, `rounds = 3`, `shots = 64`). Train and eval seeds are strictly disjoint.
- **Matched modes (paired CRN on identical seeded trajectories):**
  - `A_static`: Fixed uniform Q7.8 weight (`p=0.01`).
  - `B_syndrome_only`: Layer 2 estimator + R2D2 graph agent (`enable_control=False`).
  - `C_control_only`: Layer 2 estimator conditioned on control features with syndrome features masked to `0.0`.
  - `D_joint`: Layer 2 estimator + R2D2 graph agent (`enable_control=True`).
  - `E_oracle`: Offline non-deployable upper bound using hidden simulator ground-truth rates (never passed to online layers).
- **Primary endpoints:** Seed-averaged Z-basis logical error rate (`z_ler`) and offline mechanism attribution accuracy (`R_S`, `R_P`, `R_B`).
- **Statistical inference:** Paired seed-level differences (`D-A`, `D-B`, `D-C`, `B-A`, `E-A`, `E-D`), bootstrap 95% CIs (`2,000` resamples), paired `t`-test and Wilcoxon signed-rank `p`-values, Holm-Bonferroni correction across the 6 comparisons, and Wilson 95% shot-level intervals.
- **Null/adverse reporting:** All results (including null, non-significant, or adverse shifts) are reported verbatim without re-running or cherry-picking seeds.
- **Reproduction command:** `PYTHONPATH=. python scripts/run_v4_matched_modes.py --distance 3 --n-eval-seeds 20` (and `--distance 5`).
