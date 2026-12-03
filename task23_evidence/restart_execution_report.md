# Task 23 — Execution Evidence

Date: 2026-12-01
Branch: layer3-slow-loop-software
Base evidence commit: 5301735

## Training audit
See restart_training_audit.txt.
The trained R2D2 checkpoint is present and loaded by the tests.
Training data provenance was not found. Tirtha says the work is currently in the testing phase; the formal train/calibration/test split has not yet been specified or confirmed.

## Calibration audit
See restart_calibration_audit.txt.
Recalibration action and histogram-reset logic are present.
Tirtha confirmed that the expected calibration output is the fitted 21-D theta_21 noise parameters and that the existing implementation already provides this path. A separate calibration artifact is not required. The calibration shot count remains unconfirmed. Fresh daemon runtime evidence records dual-basis L-BFGS calibration-fit timing: mean 168.30 us and maximum 327.48 us across 9 fit epochs.

## Fresh calibration-fit runtime evidence

Evidence file: `task23_evidence/heldout_runtime_metrics.json`.

- Calibration fit epochs: 9.
- Mean calibration fit time: 168.30 us.
- Maximum calibration fit time: 327.48 us.
- Mean calibration input rounds: 234.67.
- Updated daemon build and direct held-out replay: PASS.

## Calibration-to-weight trace
See restart_weight_trace.txt.
L3-FLOW-005 verifies bit-for-bit delivery of the fitted 21-D theta
estimate into R2D2. Source tracing establishes R2D2 influence on
candidate weights and the scheduler/HAL commit path.
Tirtha confirmed theta_21 is the expected calibration output; L3-FLOW-005 verifies its bit-for-bit delivery into R2D2. A separate calibration-output artifact is not required.

## Test and smoke-test evidence
L3-FLOW-005: PASS.
L3-FLOW-015: PASS (smoke-test/path validation; not a complete held-out experimental evaluation).
Held-out scenario: heldout_multi_pair_12_67.
Seed: 2026.
Rounds: 2048.
Fallback events: 0.
LER: 0.08301 versus static B0 LER 0.15674.
LER reduction: 47.04%.

The held-out command uses --backend physical, while the metrics identify
the syndrome source as deterministic_simulation_generator. This does
not establish a real physical-hardware measurement run. FLOW-015 test
metadata describes simulation-bridge execution, so the metadata and
held-out command are inconsistent.

## Verification status
PARTIALLY VERIFIED.

Verified:
- Fitted 21-D estimate reaches R2D2.
- R2D2 influences candidate weights and the commit path.
- L3-FLOW-015 smoke test passes the recorded LER comparison.
- No fallback events were recorded in the smoke-test metrics.

Not established:
- Formal train/calibration/test split (not specified during the current testing phase).
- Calibration shot count.

The measured fit time covers dual-basis L-BFGS fit calls only; it does not
measure the full estimator/controller/weight-update cycle. Mean calibration
input rounds (234.67) are not asserted to be calibration shots.

Fisher confidence-interval Monte Carlo trials are not substitutes for
deployment calibration shots.

## Physical-backend access audit

The current Codespaces user cannot read or write `/dev/mem`. In
`weight_reg_driver.c`, `wrd_open()` falls back to an in-memory register
bank and sets `is_emulated = 1` when opening `/dev/mem` fails or when
`mmap()` fails. The physical HAL dispatch calls this driver and does not
reject that fallback.

The `physical_backend` metrics label identifies the selected backend
enum, not successful physical MMIO access. FLOW-015 also reports
`deterministic_simulation_generator` as its syndrome source.

Therefore, physical hardware execution is not demonstrated by the
available evidence. The historical FLOW-015 metrics do not expose
`is_emulated`, so the exact register mode used by that historical run
cannot be confirmed retrospectively.

## Additional fallback FSM verification

Built set5_test_fsm_transitions successfully and ran:
- L3-MATH-056: PASS — exact fallback bank-selection invariants.
- L3-MATH-059: PASS — repeated-fault escalation and stability; 53 triggers.
- CTest: 2/2 passed.
- Source commit: bf499ac.

This is unit-test evidence for fallback behavior, not evidence of a
fallback event during the held-out replay. FLOW-015 recorded zero
fallback events.
