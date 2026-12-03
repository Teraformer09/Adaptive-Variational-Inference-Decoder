# Task 29 — Temporal-state reset ablation

## Status
Completed software experiment; manuscript linkage and independent review pending.

## Experimental design
- Seeds: 2026–2057 (32 seeds)
- Noise families: gaussian_stationary, ou_drift, nonstationary_burst
- Epochs per family/seed: 16
- Window rounds: 256
- Shots per arm: 393,216
- Policy: fixed action 1 (ADAPTIVE_PAIR_K4)
- Qubit gains: fixed at zero
- OFF arm: action 1 recalibrate flag forced False
- ON arm: action 1 recalibrate flag forced True
- Source files and SHA-256 hashes: recorded in calibration_ablation_rerun.json

This is a controlled software ablation of the temporal-state reset flag.
It is not a comparison of the complete adaptive policy against a static
policy, and it is not a physical-hardware experiment.

## Results

| Metric | Reset OFF | Reset ON |
|---|---:|---:|
| Shots | 393,216 | 393,216 |
| Decoded failures | 24,563 | 23,542 |
| Logical error rate | 0.06246694 | 0.05987040 |

- Paired mean LER difference (ON − OFF): -0.00259654
- Seed-bootstrap 95% CI: [-0.00346375, -0.00172933]
- Relative LER reduction versus OFF: approximately 4.16%
- Seeds improved: 27
- Seeds regressed: 5
- Static failure counts identical between arms: yes
- Action set in both arms: action 1 only

## Interpretation and limitations
The forced reset arm had lower LER in this experiment. The result supports
only the claim that enabling the temporal-state reset flag improved this
fixed-action software experiment under the tested seeds and noise families.

Important qualification: the estimator initially starts with temporal_beta
0.55. The action configuration sets beta to 0.65 for subsequent epochs.
Both arms share this initialization and action configuration. Therefore,
do not describe the experiment as beta=0.65 from the first epoch.

The ON/OFF comparison isolates the reset flag within this harness. It does
not establish the benefit of the full trained adaptive controller, prove
generalization to untested noise families, or validate hardware behavior.

## Archive and manuscript reconciliation
No matching archived figure/table or manuscript claim has yet been identified
for this new ablation. Do not substitute these numbers for existing Group A,
B, C, E, F, F10, or BM results.

Any manuscript use must label this as a separate fixed-action software
ablation and state its tested conditions and limitations.

## Discrepancy / ownership record
- Finding: new controlled reset-flag ablation; not yet reconciled to a frozen
  manuscript figure or table.
- Owner: TBD — confirm the responsible Layer 2 estimator/generator owner.
- Independent reviewer: TBD.
- Manuscript action: include only if the manuscript owner approves a separate,
  narrowly worded result; otherwise retain as supplementary audit evidence.
- Closure condition: verify source revision, reproduce the saved result,
  identify whether any manuscript claim depends on this mechanism, and obtain
  owner/reviewer sign-off.

## Evidence files
- run_calibration_ablation.py
- calibration_ablation_rerun.json
- This note

