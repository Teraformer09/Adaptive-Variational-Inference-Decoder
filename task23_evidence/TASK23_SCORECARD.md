# AVID Task 23 Evidence Scorecard

## Task
Check calibration output reaches Tirtha's weight update and Sachin can replay
the held-out case. Record split, calibration shot count, elapsed time and fallback.

## 1. Held-out replay

- Scenario: heldout_multi_pair_12_67
- Seed: 2026
- Rounds: 2048
- Window: 256
- R2D2 checkpoint loaded: true
- Direct replay exit status: 0
- L3-FLOW-015: PASS
- Static LER: 0.15674
- Adaptive LER: 0.08301
- LER reduction: 47.04%
- Fallback events: 0
- Final FSM state: 0 (NORMAL_ADAPTIVE)
- Adaptive epoch commits: 9
- Weight-bank commits: 10
- Epoch commit reconciled: true

Note: the metrics identify the syndrome source as deterministic_simulation_generator.
This is not evidence of a physical hardware measurement run.

## 2. Estimator/controller/weight path

- Fitted 21-D theta is passed to R2D2.
- L3-FLOW-005 checks bit-for-bit theta delivery.
- R2D2 supplies qubit gains, pair-weight scale, action and recalibration flag.
- Model probabilities and controller gains feed Q7.8 candidate-weight generation.
- Fallback FSM selects the candidate or fallback weights.
- Scheduler/HAL commits selected weights.

## 3. Recalibration action

- FAST_RECALIBRATE_K5 is action ID 4.
- Held-out action histogram: [0, 0, 1, 6, 2, 0].
- Action ID 4 was selected twice according to the histogram.
- Final action ID 3 is DAMPED_PRIOR_K4.
- The recalibration flag resets/replaces smoothed histograms.
- Expected calibration output: fitted 21-D theta_21 noise parameters (confirmed by Tirtha).
- Existing implementation provides this path; a separate artifact is not required.
- Calibration shot count remains unconfirmed. Dual-basis L-BFGS calibration-fit timing is measured in the fresh runtime evidence below.

## 4. Required provenance fields

| Required item | Evidence |
|---|---|
| Train/calibration/test split | Not specified during current testing phase; confirmation pending |
| Calibration shot count | Pending confirmation |
| Calibration-fit elapsed time (dual-basis L-BFGS only) | VERIFIED: mean 168.30 us; max 327.48 us; 9 fit epochs |
| Held-out replay | PASS |
| Fitted estimate reaching R2D2 | VERIFIED: L3-FLOW-005, 21/21 bitwise match |
| R2D2 influence on candidate weights and commit path | SOURCE PATH ESTABLISHED |
| Separate calibration artifact | Not required according to Tirtha |
| Fallback during held-out replay | 0 events |
| Final FSM state | NORMAL_ADAPTIVE |

Do not substitute estimator timing for calibration timing.
Do not count Fisher confidence-interval Monte Carlo trials as deployment
calibration shots.

## 4A. Fresh calibration-fit runtime measurement

- Evidence: `task23_evidence/heldout_runtime_metrics.json`
- Updated daemon build: PASS (`avid_daemon_under_test`)
- Direct held-out replay: exit status 0
- Calibration fit epochs: 9
- Mean calibration fit time: 168.30 us
- Maximum calibration fit time: 327.48 us
- Mean calibration input rounds: 234.67
- These timings cover the dual-basis L-BFGS fit calls, not the full
  estimator/controller/weight-update cycle.
- Input rounds are not asserted to be calibration shots.

## 5. Evidence files

- heldout_replay.log
- heldout_metrics.json
- heldout_metrics_pretty.json
- training_provenance_search.txt
- r2d2_training_search.txt
- recalibration_to_weight_source.txt
- flow_005_r2d2_delivery.log
- heldout_runtime_metrics.json

## 6. Conclusion

The existing theta_21-to-R2D2-to-weight-update path is demonstrated.
L3-FLOW-005 verifies fitted-estimate delivery into R2D2, and source
tracing establishes R2D2 influence on candidate weights and the
scheduler/HAL commit path. Tirtha confirms theta_21 is the expected
calibration output; a separate artifact is not required.

L3-FLOW-015 is a smoke-test/path-validation result. It passes the
recorded LER comparison and reports zero fallback events, but does not
establish a complete held-out experimental evaluation. The formal data split and calibration shot count remain unconfirmed.
A fresh daemon runtime measurement records dual-basis L-BFGS calibration-fit timing: mean 168.30 us and maximum 327.48 us across 9 fit epochs.

Task 23 is therefore PARTIALLY VERIFIED. Calibration-fit timing and the held-out replay path are measured, but the formal data split and calibration shot count remain unconfirmed.

## Additional verification — L3-FLOW-005

- Build target: `set3_solver_call_path`
- Build result: PASS
- CTest: `L3-FLOW-005`
- Fresh CTest result: PASS (1/1)
- Test executable: `build/layer3_standard/set3_pipeline_flow/set3_solver_call_path`
- Test duration: 0.01 sec
- Evidence log: `task23_evidence/flow_005_r2d2_delivery.log`
- What it verifies: fitted 21-parameter noise-model theta is passed to the R2D2 controller, with bit-for-bit equality checked by the test.
- Interpretation: controller input delivery is verified. Tirtha confirms theta_21 is the expected calibration output. Calibration-shot count remains unverified. Calibration-fit runtime is measured separately; full estimator/controller/weight-update timing is not established by this measurement.

## 7. Physical-backend access audit

- The current Codespaces environment has `/dev/mem`, but the active user
  cannot read or write it.
- `wrd_open()` attempts `open("/dev/mem", O_RDWR | O_SYNC)`.
- If that open fails, the driver sets `is_emulated = 1` and initializes
  the in-memory `sim_regs` register bank.
- If memory mapping fails, the driver follows the same emulation fallback.
- `avid_hal_open()` dispatches the physical backend to this driver and
  does not itself reject the emulation fallback.
- The metrics backend label reflects the selected backend enum; it does
  not establish that physical MMIO was successfully mapped.
- The held-out metrics identify the syndrome source as
  `deterministic_simulation_generator`.

Conclusion: physical hardware execution is not demonstrated. The current
Codespaces environment is expected to use emulated registers when this
physical-backend path is opened. The historical FLOW-015 metrics do not
record `is_emulated`, so the exact register mode of that historical run
cannot be established retrospectively.

## Additional verification — fallback FSM unit tests

- Build target: set5_test_fsm_transitions
- Build result: PASS
- L3-MATH-056: PASS — fallback bank-selection invariants verified.
- L3-MATH-059: PASS — 2 HOLD_LAST_GOOD transitions followed by escalation to SAFE_STATIC_PRIOR; 53 fallback triggers verified.
- Source commit: bf499ac
- CTest result: 2/2 passed.

These tests verify fallback FSM behavior independently. They do not
indicate that fallback was triggered during the held-out replay;
the recorded FLOW-015 metrics report zero fallback events.
