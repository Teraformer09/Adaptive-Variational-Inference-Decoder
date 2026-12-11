# AVID_UNIFIED_RC_2026-12-11: independent acceptance report (DRAFT)

Reproducer: Sachin Kurup. Date: 11 December 2026. Not yet reviewed by the reproducer.

All results are from simulation. Nothing here is a hardware measurement.

## 1. Setup

- Fresh clone of `AVID_EPJ_Patches`. Tests T1-T5 run at the frozen commit `282d616f1a330f72b4e66294ca5551c44e773224` (tree `fb704d7f`).
- Linux x86_64 container (Ubuntu 24.04, GCC 13.3.0, Verilator 5.020), built from `dependencies/Dockerfile`, **emulated on an Apple Silicon Mac**. Changes to the Dockerfile: packages fetched over HTTPS, `git` and `ca-certificates` added.
- Tests ran with networking off.

## 2. Reproduction against the published hashes

| Test | Records | `results.jsonl` SHA-256 vs published | Verdict |
|---|---:|---|---|
| T1 | 180 | identical | PASS |
| T2 | 70 | identical | PASS |
| T3 | 400 | identical | PASS |
| T4 | 180 | identical | PASS |
| T5 | 40 | identical | PASS |

Repeated with new seeds (seed base 124815, salt `sachin-independent-2026-12-11`): all five PASS.

## 3. Verdicts

**Pair gain: PASS.** On `correlated_noise`, error rate relative to static is -50.3% (projection) and -50.6% (trained policy) on new seeds.

**Single-hot regression: FAIL under the default configuration.**
Without calibration, the matched single-hot case gives +204% (projection) and +206% (trained policy) relative to static.
With 256 labels and the default rule `veto`, the trained policy `avid_r2d2` is still far above static:

| Scenario (30 new seeds, 256 labels) | Mode | veto | hybrid_a | hybrid_ab | static |
|---|---|---:|---:|---:|---:|
| alias_single_hot_matched | joint_dp_proj | 3.441 | 3.461 | 3.324 | 3.246 |
| alias_single_hot_matched | avid_r2d2 | 8.962 | 7.054 | 3.340 | 3.246 |
| heldout_alias_single_08 | joint_dp_proj | 5.448 | 5.497 | 4.919 | 4.494 |
| heldout_alias_single_08 | avid_r2d2 | 9.442 | 6.562 | 4.975 | 4.494 |
| heldout_multi_pair_12_67 | joint_dp_proj | 6.401 | 5.850 | 5.850 | 15.696 |
| heldout_multi_pair_12_67 | avid_r2d2 | 6.246 | 6.086 | 5.690 | 15.696 |
| correlated_noise | joint_dp_proj | 4.458 | 4.472 | 4.472 | 8.773 |
| correlated_noise | avid_r2d2 | 4.403 | 4.422 | 4.422 | 8.773 |

Values are logical error rates in percent. `hybrid_ab` removes most of the harm but stays slightly above static on both single-hot cases (95% bootstrap intervals on the difference exclude zero).
These are new seeds on the same scenarios, not new noise regimes.

**Trained policy vs estimator alone: no benefit shown; harmful with the default rule on single-hot cases.**
Paired by seed, new seeds, T1/T3 data:

| Case | Policy vs estimator-only (95% interval) |
|---|---|
| No labels, four scenarios | -2.5% to +0.5%; all intervals include zero |
| Pair scenario `heldout_multi_pair_12_67`, 256 labels | -1.6% [-4.4, +1.1] |
| Single-hot `heldout_alias_single_08`, 256 labels, `veto` | **+81.6% [+74.6, +88.7]** |

The reproduction seeds give the same picture (+83.1% in the last row; the pair scenario shows a small gain of about 2-3%).

**Scheduler: PASS** for the tested range. T2 passes all 14 (window, delay) cells; T5 finds no starved runs and no software/RTL mismatch in 20 paired runs. Delays are counted in rounds and are simulated.

**No data leakage: PASS for the truth sidecar.** The decoder was run twice on identical syndromes, once with the real truth file and once with it shuffled (2 scenarios, 3 modes, with and without labels, one seed). Weight checksums were identical at every epoch; only the failure counts changed.
Not covered: other leakage paths. `tests/unit/test_leakage_audit.py` audits the Python estimators, not `avid_daemon`.

Gate tests (`test_leakage_audit`, `test_sidecar_truth_scoring`, `test_layer1_matched_four_mode_replay`, `test_frozen_binary_calibration_rules`): 12 passed.

## 4. Full 13-stage gate and 31-minute soak

- Gate (`run_publication_gate.sh --clean --require-clean-git --soak-seconds 0`, commit `818db2c`, pytest 9.2.0): **FAIL** (exit 1). Stage 6b: 437 passed, 0 skipped. Stages 12-13: 78 passed, 1 failed (`test_s1_to_s8_protocol_deliverables_verified`: proposition P3 not passed).
  - Cause: S4 treats a parameter as identifiable if its observability leverage is >= 0.25, and eight parameters equal 0.25 to within rounding. This run counted 19 identifiable, the committed results 12. Parameter index 12 (leverage 0.25) has bias -0.0307, above the 0.025 limit: it was counted here and excluded in the committed run. The P3 pass therefore depends on floating-point rounding.
- 31-minute RTL soak: not run.

- After this run, `dbe08b9` archived the team's own 13-stage gate and soak for `818db2c`: P3 passed there with 12 identifiable parameters (max bias 0.0153), consistent with the tie described above.

## 5. Discrepancies in the release package

1. At `818db2c`, `RELEASE_MANIFEST.json` and `RESULTS/manifest.csv` were listed but absent. **Resolved** by `dbe08b9`.
2. At the time of this run the tag `AVID_UNIFIED_RC_2026-12-11` was not on the remote. **Resolved:** it now points to `dbe08b9`.
3. The checklist asks for `FREEZE_MEMO.pdf` and the manuscript as PDF or DOCX; both are Markdown.
4. The published G5 comparison covers commit `282d616`; the branch head is `818db2c`.
5. `README_FIRST.md` requires Linux x86_64; this run emulated it.
6. With the toolchain from `dependencies/Dockerfile` (pytest 7.4.4), gate stage 6b stops: five `tests/layer4` files fail to import (`'common' is not a package`). With pytest 9.2.0 all 437 tests load. `requirements-dev.txt` allows `pytest>=7.4.0`; it should require 8 or later.

## 6. Recommendation

1. Change the default calibration rule from `veto` to `hybrid_ab`, or state plainly that the default trained policy roughly doubles to triples the error rate on matched single-hot noise.
2. Do not claim the trained policy improves on the estimator.
3. Put a tolerance on the 0.25 identifiability threshold and re-evaluate P3.

## Files

Raw results: `results/`. Logs and scripts: `logs/`. Figures: `figures/`. Container files: `env/`.

## 7. Added tests: burst, readout, streak, stationary, dropout

Commit `282d616`, seeds 124815-124844 (30), window 256, 1,260 runs, 0 failed. Change in logical errors vs static, whole run, 95% bootstrap interval. These have no published hashes to compare with.

| Case | Estimator only | Trained policy |
|---|---|---|
| Readout flips | -31.1% [-31.9, -30.3] | -30.8% [-31.7, -29.9] |
| 3-qubit streak | -13.8% [-14.9, -12.7] | -14.3% [-15.6, -13.0] |
| Stationary noise | +3.7% [+2.0, +6.3] | +1.7% [+0.5, +3.4] |
| 5,000-round burst in 12,288 rounds, delay 0 | -34.2% | -32.5% |
| Same, delay 1,500 rounds | -19.6% | -18.0% |
| Same, delay 5,000 rounds | +11.2% | +10.6% |
| Hot pair, 0 to 10% of rounds dropped | -49.8% to -50.6% | -50.1% to -50.6% |
| Hot single, 0 to 10% of rounds dropped | +202.5% to +204.3% | +203.0% to +205.6% |

Dropout was simulated by marking packets invalid in the replayed stream; dropped rounds are not decoded or scored. Drops were independent, not in long gaps.

Figures: `figures/`. Raw results: `results/gaps/`. Scripts: `logs/gaps.py`, `logs/figures.py`.
