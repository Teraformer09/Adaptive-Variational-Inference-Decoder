# Task 29 — Archived Rerun vs Final Figures and Tables
## Discrepancy, ownership and manuscript-claim audit

**Repository:** Adaptive-Variational-Inference-Decoder  
**Audit branch:** task22-fixture-trace  
**Audit date:** 2026-12-03

## 1. Executive summary

The archived evidence is not yet a single internally reconciled publication snapshot.

The main issue is that the publication summary and archived publication-gate log are dated November 30, while several Group E/F and BM3/BM4 JSON results were regenerated on December 3. Figures 04–06 remain dated November 30. Therefore, the latest JSON results cannot automatically be treated as the data underlying the currently archived figures.

Some rerun evidence is now available:
- Group E RTL rerun: PASS, 512,122 cycles.
- Groups E+F and BM3/BM4 fresh rerun: PASS.
- Layer 2 C++/Python parity: 2/2 tests PASS at commit f1cf5d5.
- Calibration ablation: fresh rerun reproduced the recorded aggregate metrics.

These results support specific software/simulation checks. They do not establish physical-hardware validation or prove that every final manuscript figure was regenerated from the latest archived results.

## 2. Confirmed discrepancies

### D1 — Publication-gate generations are inconsistent
**Evidence:** Archived publication-gate log and master summary are dated November 30. The old log reports Group C and Group F failures and an overall failed gate. The master summary reports an overall passed gate. December 3 JSON results subsequently report Group C, Group F and BM3/BM4 passing.

**Impact:** The archived log, summary and later JSON files do not form one demonstrably synchronized gate run.

**Owner:** Publication-gate / integration maintainer — confirm actual owner.

**Required action:** Regenerate the gate log, master summary and report from one identified run, or explicitly label the files by run generation. Record exact commands, commit IDs, timestamps and hashes.

**Manuscript narrowing:** Do not describe the archived publication gate as one fully reproducible, internally consistent run until the generations are reconciled.

### D2 — Figures 04–06 predate the latest Group E/F and BM3/BM4 JSON
**Evidence:** Figure 04, Figure 05 and Figure 06 outputs are dated November 30. Group E, Group F and BM3/BM4 JSON results were regenerated on December 3.

**Impact:** The current archive does not establish that Figures 04–06 reflect the December 3 results.

**Owner:** Figure-generation / publication-plot maintainer — confirm actual owner.

**Required action:** Identify the exact JSON inputs used by the figure generator. Regenerate Figures 04–06 from the intended final JSON files and record input/output hashes, or retain the November 30 figures and label them as belonging to the earlier run.

**Manuscript narrowing:** Do not attribute December 3 rerun results to the November 30 figures without a verified input-to-figure trace.

### D3 — BM4 timing values have different provenance and measurement scope
**Evidence:** Two archived BM4 JSON files report substantially different mean L-BFGS fit times:
- One reports approximately 6.78–8.74 ms.
- Another reports approximately 23.1–24.7 ms.

The BM4 script measures `fit_lbfgs` using `perf_counter`. Its causal commit-round estimate uses an assumed 1 microsecond per round; this is not a measured physical commit latency.

The separate 82-feature benchmark reports `mean_step_us=32.1226` for repeated C++ `rt2.step()` calls using one dummy observation. It does not measure the complete estimator/controller/observation pipeline.

**Impact:** These measurements are not interchangeable and do not establish full end-to-end deployment latency.

**Owner:** BM4 benchmark and runtime maintainer — confirm actual owner.

**Required action:** Identify the exact source run for each archived BM4 JSON. Rerun with a documented configuration and measure the complete intended pipeline if an end-to-end latency claim is required.

**Manuscript narrowing:** Describe the existing values as software-component timings or estimates, with the measured scope stated explicitly. Do not call them physical-hardware or full end-to-end latency measurements.

### D4 — BM4 archived and fresh slow-loop latency values differ
**Evidence:** Earlier archived checklist values are approximately 6.42–6.63 ms; the December 3 rerun reports approximately 1.04–1.60 ms. The fresh rerun remains below the stated 10 ms deadline, but the difference is material.

**Impact:** The latency result needs a traceable run/configuration lineage before one value is selected for publication.

**Owner:** BM3/BM4 benchmark maintainer — confirm actual owner.

**Required action:** Recover the earlier input JSON and runner configuration if available. Record the exact command, commit, configuration and timing scope for both generations.

**Manuscript narrowing:** Do not present the two latency sets as equivalent repeated measurements until their provenance and measurement conditions are reconciled.

### D5 — Manuscript frozen manifest and archive summary disagree on Layer 3/Layer 5 commits
**Evidence:** The archive summary lists Layer 3 `91f6038` and Layer 5 `188b766`; the manuscript frozen manifest lists Layer 3 `b49d0ea` and Layer 5 `d3159f3`.

**Impact:** The exact source snapshot behind the manuscript is ambiguous.

**Owner:** Release / manuscript integration maintainer — confirm actual owner.

**Required action:** Identify the intended frozen commits and regenerate the provenance manifest from that exact snapshot.

**Manuscript narrowing:** Do not claim a single frozen multi-layer source revision until these commit IDs are reconciled.

### D6 — Table 7 and Figure 11 report different Layer 3 test counts
**Evidence:** Table 7 reports 260 tests; Figure 11/supplement reports 257.

**Impact:** The reported test count is inconsistent.

**Owner:** Layer 3 test/report maintainer — confirm actual owner.

**Required action:** Recompute the count from the exact test inventory and state whether skipped, parameterized or excluded tests account for the difference.

**Manuscript narrowing:** Use one explicitly defined test-counting rule and update all affected tables and figures.

### D7 — Table 13 labels Git commit identifiers as SHA-256 digests
**Evidence:** The listed identifiers are 40-character Git commit IDs, not 64-character SHA-256 hashes.

**Impact:** The provenance terminology is incorrect.

**Owner:** Manuscript / reproducibility documentation maintainer — confirm actual owner.

**Required action:** Rename the column to Git commit ID, or provide actual SHA-256 file hashes in a separate column.

**Manuscript narrowing:** Do not call 40-character Git commit IDs SHA-256 digests.

## 3. Scientific and scope limitations requiring explicit wording

### D8 — Oracle and observable-only decoder distinction
The 5.71% oracle LER is a rate-aware oracle result, not an observable-only decoder result.

**Owner:** Scientific-methods / manuscript lead — confirm actual owner.

**Required action:** Define the oracle information available and distinguish it from information available to the deployed decoder.

**Manuscript narrowing:** Do not describe the rate-aware oracle as an achievable observable-only decoder baseline.

### D9 — Identifiability limits
The stationary rank is 9 with nullity 12. This does not support a claim that all 21 parameters are independently identifiable from stationary observations.

**Owner:** Identifiability analysis owner — confirm actual owner.

**Required action:** State the rank/nullity conditions and distinguish stationary from temporal and dual-basis results.

**Manuscript narrowing:** Restrict identifiability claims to the tested observation regimes and reported ranks.

### D10 — Finite-distance and OOD generalization limits
The available finite d=3/d=5 experiments do not establish an asymptotic threshold. OOD evidence covers four synthetic families with N=96.

**Owner:** Experimental evaluation owner — confirm actual owner.

**Required action:** State tested distances, sample sizes and synthetic-family coverage.

**Manuscript narrowing:** Avoid asymptotic-threshold or broad real-world generalization claims unsupported by these finite experiments.

### D11 — RTL evidence is simulation evidence
The recorded RTL cycle counts are Verilator simulation results. The 88 ns / 136 ns values are derived from cycle counts at a nominal 250 MHz; they are not physical-hardware measurements. Vivado post-route timing closure remains separate.

**Owner:** RTL / FPGA verification owner — confirm actual owner.

**Required action:** Keep simulator, cycle count, clock assumption and physical implementation status explicit.

**Manuscript narrowing:** Limit claims to Verilator-verified RTL behavior unless post-route or hardware evidence is separately supplied.

### D12 — Group F5 evidence is incomplete for independent reproduction
The publication report records F5 as passing, with burst adaptation and recovery metrics, but also states that execution logs/raw measurements must be retained for independent reproduction.

**Owner:** Group F5 experiment owner — confirm actual owner.

**Required action:** Attach the raw execution log, measurements, configuration and run identity.

**Manuscript narrowing:** Treat F5 as reported evidence rather than independently reproducible evidence until raw artifacts are available.

## 4. Newly saved Layer 2 parity evidence

**Evidence directory:** `task29_evidence/layer2_parity/`

**Source commit:** `f1cf5d5f98bd11ee795db7be51c0c6ff387c3cda`

**Environment:** g++ 13.3.0; Python 3.14.2; pytest 9.2.0.

**Result:** 2/2 tests passed:
- `test_dep01_v2_82d_cpp_python_numerical_parity_and_latency`
- `test_dep02_checkpoint_version_distinction_and_v1_reproducibility`

**Runtime:** 6.16 seconds.

**Artifacts:** `source_manifest.txt` and `pytest_parity.log`.

**Scope limitation:** This verifies the specific Layer 2 parity tests at the recorded source commit. It does not by itself resolve the historical Group F gate discrepancy, validate all publication figures, or establish physical-hardware performance.

## 5. Calibration ablation evidence and limitation

The calibration ablation rerun reproduced its aggregate metrics:
- 32 OFF and 32 ON per-seed records.
- 393,216 shots per arm.
- OFF failures: 24,563; LER: 0.0624669393.
- ON failures: 23,542; LER: 0.0598704020.
- Paired mean LER delta (ON-OFF): -0.0025965373.
- Seed-bootstrap 95% CI: [-0.0034637451, -0.0017293294].
- ON improved 27 seeds and regressed 5.

**Scope limitation:** This is a fixed-action software reset-flag ablation, not a full trained-policy or physical-hardware experiment. The first epoch uses temporal_beta 0.55; subsequent action configuration uses 0.65. Do not claim 0.65 applied from the first epoch.

**Owner:** Calibration ablation experiment owner — confirm actual owner.

## 6. Owner and resolution register

| ID | Responsible role (unconfirmed) | Required resolution |
|---|---|---|
| D1 | Publication-gate / integration | Reconcile gate generations |
| D2 | Figure-generation / publication plots | Trace inputs and regenerate or relabel figures |
| D3 | BM4 benchmark / runtime | Reconcile timing scope and provenance |
| D4 | BM3/BM4 benchmark | Reconcile slow-loop latency generations |
| D5 | Release / manuscript integration | Freeze intended layer commits |
| D6 | Layer 3 test/report | Reconcile test counts |
| D7 | Manuscript / reproducibility docs | Correct hash terminology |
| D8 | Scientific methods | Clarify oracle information |
| D9 | Identifiability analysis | Bound rank/identifiability claims |
| D10 | Experimental evaluation | Bound distance and OOD claims |
| D11 | RTL / FPGA verification | Separate simulation from hardware claims |
| D12 | Group F5 experiment | Supply raw evidence |
| Calibration | Calibration ablation experiment | Preserve scope and raw rerun artifacts |

Names are intentionally left unassigned because the archived evidence does not establish individual ownership.

## 7. Publication-readiness checklist

- [ ] Reconcile publication log, master summary and December 3 JSON generations.
- [ ] Trace Figures 04–06 to exact JSON inputs; regenerate or label as November 30 outputs.
- [ ] Reconcile BM4 timing JSON provenance and measurement scope.
- [ ] Reconcile frozen manifest Layer 3/Layer 5 commits.
- [ ] Reconcile Table 7 and Figure 11 test counts.
- [ ] Correct Table 13 hash terminology.
- [ ] Narrow oracle, identifiability, finite-distance, OOD and RTL claims.
- [ ] Attach raw Group F5 evidence.
- [x] Save Layer 2 parity rerun manifest and passing test log.
- [x] Record calibration ablation rerun metrics and scope limitations.

## 8. Overall audit conclusion

The archive contains passing rerun evidence for selected software and RTL checks, but the final figures, publication-gate records, timing claims and frozen source manifest are not yet fully reconciled.

The manuscript should use claims bounded by the exact evidence and measurement scope. In particular, November 30 figures should not be presented as verified outputs of December 3 JSON reruns; component-level software timings should not be described as physical or full end-to-end latency; and Verilator results should not be described as post-route or hardware validation.

This report records the discrepancies and responsible roles. Individual owner names and closure status require confirmation by the project maintainers.


## Layer 5 archived rerun update — December 3, 2026

**Rerun results:** Set 4 passed 8/8 checks (L5-FLT-11 through L5-FLT-18). Set 5 passed 18/18 checks (L5-HW-01 through L5-HW-18). Total: 26/26 checks passed.

**Evidence:** `task29_evidence/layer5_set4_results.jsonl` and `task29_evidence/layer5_set5_results.jsonl`. The reruns were executed from the `avid/` checkout and copied into this report repository.

**Resolved test failures:** L5-FLT-15 passed after correcting the standalone testbench source path to an absolute path. L5-HW-01 passed after building the dedicated Verilator model with the bound SVA source included; the generated C++ model contains the expected assertion symbol.

**Provenance discrepancy remains open:** The current Codespaces rerun reports Verilator 5.020, while the archived Layer 5 provenance/test description identifies Verilator 5.048. The checks passed in the current environment, but this does not establish an identical Verilator 5.048 rerun. Reconcile the tool version or qualify the manuscript/build-provenance claim.

**Scope:** These results establish the recorded software/static checks and Verilator-based RTL checks only. They do not establish physical FPGA or post-route hardware validation.
