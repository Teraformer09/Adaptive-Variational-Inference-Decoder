# AVID calibration record (Week 4 draft)

Dhaya and Tirtha. Simulation only, d=3. These runs generate their own stimulus; they are not AVID-DQ v1 or v2 runs.

## Results and where they come from

| ID | Result (logical Z error) | Experiment | Stimulus / data | Revision | Backend |
|---|---|---|---|---|---|
| C1 | At syndrome 0x4 the pair case changes decision; the single case does not | `avid_r2d2`, `hybrid_ab`, 512 labels, seed 6000, calibration seed 100006000 | `correlated_noise` (pair), `alias_single_hot_matched` (single) | `a832073` + logging-only patch (PR #44) | Native Verilator RTL |
| C2 | Held-out pair 15.47% → 6.95% | Pair projection vs none, no labels, 30 seeds | `heldout_multi_pair_12_67` | `5fb309c` | Not recorded (see below) |
| C3 | Matched single 3.41% → 9.86% (static 3.25%) | Same protocol as C2 | `alias_single_hot_matched` | `5fb309c` | Not recorded (see below) |
| C4 | Held-out single −66.6% estimator, −40.8% R2D2 | `veto`, 256 labels vs none, 50 seeds | `heldout_alias_single_08` | `3e75ef7` + analysis patches | C++ bridge |
| C5 | Matched single: veto 8.96%, `hybrid_ab` 3.34%, static 3.25% | 256 labels, 30 seeds (PR #29 reproduction) | `alias_single_hot_matched` | `282d616` | Verilator 5.020, emulated x86_64 |
| C6 | All 16 calibrated-vs-uncalibrated rows match | 10 seeds (#47) | Four scenarios | `a40941f` (post-freeze) | C++ fallback |
| C7 | Task 17 (below) | 16 trajectories, 256 labels, `hybrid_ab` | Rajni's repo, `task18-final-handover` | `8f51dd8` (17 Dec) | Rebuilt daemon, C++ fallback |

C2–C6 were checked against stored results, not rerun.

## Task 17: label-distribution mismatch

All calibrated trajectories sampled labels from `alias_single_hot_matched` while decoding other noise families. The script records `calibration_distribution_matched: False`.

| Split | Uncalibrated | Original labels | Matched labels |
|---|---|---|---|
| Test (12) | 3.88% | 5.72% | 3.87% |
| Held-out (4) | 6.44% | 10.86% | 5.49% |

A second run gave 5.70% and 10.85% for the original labels; the other two columns were identical. The cause of that difference is not established. "Matched" means the nearest built-in scenario. No confidence intervals were computed.

## Residual regressions

| Case | Comparison | Note |
|---|---|---|
| Abrupt switch (C7) | 3.11% uncalibrated → 3.92% matched labels | No matching label scenario exists |
| Matched single, no labels (C3) | 3.41% → 9.86% | Pair projection causes harm |
| Matched single, `veto` (C5) | 8.96% vs static 3.25% | `hybrid_ab` reduces it to 3.34% |
| Non-alias regimes (Tirtha's WP5 report) | 4.18% → 7.19% with calibration | Reported; source and cause not checked |

## Backend for C2 and C3

The stored summaries do not record which bridge build was used. The runner (`scripts/run_v3_project_pairs_ablation.py`) launches `emulator/bridge/build/avid_cosim_bridge`, and `AVID_USE_VERILATOR` defaults to OFF, which builds the C++ fallback. Do not cite C2 or C3 as native RTL results.

## Task 17 dataset and benchmark

Rajni's Dataset V1 has 84 trajectories of 4,096 rounds: 56 train, 12 validation, 12 test, 4 held-out. The 16 benchmark trajectories in C7 are its 12 test and 4 held-out trajectories (same IDs, partitions and seeds).

## Circuit check update (replaces the earlier circuit status)
- AVID d=3 circuit (layer1-noise-stimulus, b663c25): test vector gives s_x=0x4, s_z=0x1.
- Sherbrooke readout P(1|0)=0.005371 (physical 125, 123) traced to the repetition-code syndrome: 22 and 23 counts in 4096 shots (readout noise only).
- Repetition code to AVID fault rates: unsupported mapping.
