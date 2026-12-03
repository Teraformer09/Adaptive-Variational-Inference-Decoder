# Task 27 — Limitations and Evidence Ledger

Purpose: Record what the current evidence establishes, what remains uncertain, and what must be checked before manuscript approval.

| ID | Area | Current evidence / limitation | Required action | Status |
|---|---|---|---|---|
| L1 | d=5 coset/oracle | d=5 oracle assumptions have not yet been verified in the evidence reviewed for this draft. | Dhaya to validate the d=5 assumptions or explicitly limit the exact-oracle claim to d=3. | Open |
| L2 | Readout | V2 readout configuration and results have not yet been verified. | Locate raw outputs, configuration, run ID and analysis. | Open |
| L3 | Delay and recovery | V1 QEMU/HAL records were identified, but actual injected-delay and recovery measurements still need extraction. These records are not V2 d=5/readout evidence. | Record injected delay, timebase, recovery measurement, source run and version. | Open |
| L4 | Independent reruns | Independent rerun results and the pre-registered final statistical analysis have not yet been confirmed. | Obtain rerun logs, raw data, statistical plan and reviewer confirmation. | Open |
| L5 | Figure traceability | Summary values are available, but every figure still needs a verified link to its raw CSV/JSON and run ID. | Complete the figure-source register and regenerate figures from source data. | Open |
| L6 | Adverse cases | Hot-single results show that adaptation can perform worse in some tested conditions. | Retain adverse results in the manuscript and avoid universal improvement claims. | Must be reported |
| L7 | Hardware evidence | Simulation-derived RTL cycle counts do not establish physical FPGA timing. | Label simulation and hardware evidence separately; do not claim measured silicon timing without board evidence. | Limitation |
| L8 | Calibration and leakage | Calibration must remain a separately identified optional mode; no live logical-bit oracle should be implied. | Verify data separation, calibration cost, fallback and no-label-leakage evidence. | Open |

## Approval checklist

- [ ] d=5 oracle assumptions validated, or exact-oracle scope explicitly limited to d=3.
- [ ] Readout configuration and raw results checked.
- [ ] Delay, timebase and recovery measurements traced to source runs.
- [ ] Independent reruns and pre-registered statistics reviewed.
- [ ] Every figure and table mapped to raw data and run ID.
- [ ] Positive and adverse results both represented.
- [ ] Simulation-derived timing clearly distinguished from physical hardware timing.
- [ ] Limitations reviewed by the responsible team members.
- [ ] Dr. Jain's review and approval outcome recorded.

## Review record

Reviewer:
Review date:
Decision: Pending
Required corrections:
Evidence or commit reviewed:


## Additional verification finding — Sachin Stim demonstration

Source: verification/sachin/stim_demo/avid_stim.py

Verified from source inspection:
- The circuit builder is named build_one_round(theta).
- Its docstring describes a nine-qubit code-capacity circuit with Z/ZZ noise and ideal X-check readout.
- It defines four X-check detector outcomes and logical observable X0*X3*X6.
- The sampling function compiles a detector sampler and converts four detector bits into a 4-bit syndrome index.

Interpretation:
- This is evidence of a one-round code-capacity Stim demonstration.
- It is not evidence of a distance-5 implementation.
- It is not evidence of four-round noisy measurement validation.
- Do not use this demonstration as a substitute for the required V2 d=5/readout experiment.

Status: Verified source-code scope; experiment-level d=5/readout acceptance remains open.

## Additional verification finding — delayed weight commit waveform

Source: runs/avid_v1_integration_20261120_161619_s2026/waveforms/delayed_weight_commit.vcd

VCD timescale: 1 ps.

Two observed swap_pending events:
- First: pending asserted at 91,220 ns; active_z_r[7] changed at 91,222 ns; pending cleared at 91,222 ns.
- Second: pending asserted at 146,692 ns; active_z_r[7] changed at 146,694 ns; pending cleared at 146,694 ns.

Observed assertion-to-active-weight-change interval: 2 ns for both events.
Observed active-weight-change-to-pending-clear interval: 0 ns for both events.

Scope and limitation:
- These are two observed RTL simulation transitions, not a complete request-to-commit latency characterization.
- They are simulation-derived measurements, not physical FPGA timing.
- The reset-recovery waveform and broader recovery-time characterization remain to be checked.

Status: Two waveform events inspected; broader timing and recovery acceptance remains open.

## Additional verification finding — reset recovery waveform

Source: runs/avid_v1_integration_20261120_161619_s2026/waveforms/reset_recovery.vcd

VCD timescale: 1 ps. Reset signal: active-low aresetn. Recovery endpoint: first subsequent valid_out rising transition.

Observed reset-release-to-first-valid intervals:
- Reset cycle 1: 194 ns.
- Reset cycle 2: 202 ns.
- Mean of the two observed intervals: 198 ns.

The second cycle was directly identified at reset release 31,184 ns and first valid_out 31,386 ns.

Scope and limitation:
- Only two reset cycles were inspected.
- These are RTL simulation-derived intervals, not physical FPGA measurements.
- The results do not establish worst-case reset recovery across all operating conditions.

Status: Two reset-recovery intervals measured; broader recovery characterization remains open.

## Additional verification finding — measurement and pipeline regression tests

Measurement tests:
- tests/test_measurement_parameters.py
- tests/test_measurement_registry.py
- tests/test_measurement_sampling.py
- tests/test_measurement_syndrome_integration.py
Result: 24 passed in 2.87 seconds.

Pipeline tests:
- simulation/tests/test_seven_stage_pipeline.py
- simulation/tests/test_end_to_end_pipeline.py
Result: 4 passed in 13.05 seconds.
The end-to-end test for double-buffered weight-bank atomicity passed.

Scope and limitation:
- These results establish regression-test success for the tested measurement and pipeline paths.
- They do not establish distance-5 coset/oracle validation or four-round noisy readout acceptance.

Status: 28 existing regression tests passed; d=5 and four-round noisy-readout acceptance remain open.
