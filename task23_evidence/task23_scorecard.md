# AVID Task 23 Evidence

## Held-out replay
- Test: L3-FLOW-015
- CTest result: PASS (1/1)
- Scenario: heldout_multi_pair_12_67
- Seed: 2026
- Rounds: 2048
- Window: 256
- Backend: physical_backend
- Controller: avid_r2d2
- Checkpoint loaded: true

## Runtime results
- Final FSM state: 0
- Fallback events: 0
- Adaptive epoch commits: 9
- Weight-bank commits: 10
- Epoch commit reconciled: true
- Static B0 LER: 0.15674
- AVID LER: 0.08301
- LER reduction: 47.04%
- Mean estimator time: 188.38 us
- Max estimator time: 277.48 us

## Calibration provenance
- Expected calibration output: fitted 21-D theta_21 noise parameters (confirmed by Tirtha)
- Existing theta_21-to-R2D2 path: VERIFIED by L3-FLOW-005 (21/21 bitwise match)
- R2D2-to-weight-update path: VERIFIED by source trace through candidate weights, fallback selection, scheduler and HAL commit
- Separate calibration artifact: not required according to Tirtha
- Train/calibration/test split: not specified during current testing phase; confirmation pending
- Calibration shot count: pending confirmation
- Calibration elapsed time: not verified; calibration-specific clock/profiler measurement needs confirmation

## Interpretation
L3-FLOW-005 verifies bit-for-bit delivery of the fitted 21-D theta
estimate into R2D2. The source trace establishes how R2D2 outputs
influence candidate weights and the scheduler/HAL commit path.
L3-FLOW-015 is a smoke-test/path-validation result and passes the recorded LER comparison. Its held-out command
uses --backend physical, but metrics identify the syndrome source as
deterministic_simulation_generator; this is not proof of a real
hardware experiment. FLOW-015 metadata also describes the test as
simulation-bridge execution, so its metadata is inconsistent with
the held-out command. Estimator timing is not calibration timing.

## Source trace: controller to hardware weights
- R2D2 input: histogram data and fitted 21-D theta posterior.
- R2D2 outputs: qubit gains, pair-weight scale, action and recalibration flag.
- Weight source: effective probabilities from fitted X/Z noise models.
- Weight conversion: Q7.8 quantization and pair-projected LLR conversion.
- Controller influence: R2D2 qubit gains and pair-weight scale modify candidate weights.
- Safety: fallback FSM selects candidate or safe fallback weights.
- Commit: scheduler passes selected weights to HAL hardware commit.
- Expected calibration output: fitted theta_21 noise parameters, confirmed by Tirtha.
- A separate calibration-output artifact is not required according to Tirtha.
- Recalibration flag: triggers histogram smoothing/refitting. The calibration shot count and calibration-specific elapsed time are not established by the available evidence.
