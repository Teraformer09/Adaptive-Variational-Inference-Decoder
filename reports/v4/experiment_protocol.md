# AVID V4 Experiment Protocol (Smoke Campaign)

- **Execution class:** `hardware-informed simulation` (`qiskit-aer 0.18.4` stabilizer + `scipy` midpoint unitary ODE)
- **Regimes:** `R_S` (stationary single-qubit), `R_P` (sparse AR(1) `ZZ`/`XX`/`XZ` crosstalk), `R_B` (burst + high crosstalk)
- **Splits:** Train seeds `(2026, 2027)` (`6` episodes/distance); held-out eval seeds `(3026, 3027, 3028)` (`9` episodes/distance, `64` shots/episode, `rounds=3`)
- **Seed independence:** SHA-256 stream derivation via `ExperimentSeedManager` (prevents Qiskit Aer 0.18.4 consecutive-seed shot overlap)
- **Ground-truth isolation:** `GroundTruthRecorder` is inaccessible to Layer 2 online estimators and policies; offline rewards use regime labels solely during training.
- **Baselines:** Static uniform (`p=0.01`), syndrome-only vs. control-informed estimator, tabular Q-learning (`S_t` vs. `(S_t, Z_t)`), R2D2 recurrent graph agent (syndrome-only vs. control-informed).
- **Reproduction command:** `PYTHONPATH=. python scripts/reproduce_v4_experiments.py`
