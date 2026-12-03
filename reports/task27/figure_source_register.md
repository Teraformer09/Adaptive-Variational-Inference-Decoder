# Task 27 — Figure Source Register

Purpose: Link every manuscript figure and table to its raw data, run identifier, configuration and evidence status.

| Figure/table | Evidence or result | Source / run ID | Status |
|---|---|---|---|
| V2 held-out multi-pair results | L256: 6.42%; L512: 6.28%; L1024: 6.25% | See reports/task26/results_summary.md; raw source path and run IDs to confirm | Summary available; raw-source mapping pending |
| V2 hot-pair comparison | Static 8.87%; adaptive 4.58%; relative change -48.4% | Task 25 evidence; exact raw CSV and run ID to confirm | Reported; source mapping pending |
| V2 hot-single comparison | Static 3.28%; adaptive 9.27%; relative change +182.4% | Task 25 evidence; exact raw CSV and run ID to confirm | Adverse result reported; source mapping pending |
| V2 d=5 results | No verified result recorded in this register | Run ID and raw outputs not yet located | Pending |
| V2 readout experiment | Configuration and results not yet verified | Run ID and raw outputs not yet located | Pending |
| Delay and recovery | V1 QEMU/HAL records exist; do not treat as V2 d=5/readout evidence | V1 run records; exact raw files and delay values to verify | Partial; measurements need extraction |
| RTL safety and cycle evidence | Simulation-derived cycle and transaction records | Version, run ID and raw trace to verify for each figure | Partial; not physical FPGA timing |

## Required checks

- [ ] Identify every figure and table in the current manuscript.
- [ ] Locate the raw CSV/JSON for each figure.
- [ ] Record the exact run ID, seed, configuration and repository commit.
- [ ] Confirm that plotted values can be regenerated from the raw data.
- [ ] Keep V1 and V2 evidence separate.
- [ ] Label simulation-derived timing separately from physical hardware measurements.
- [ ] Record missing or unverifiable sources in the limitations ledger.
- [ ] Obtain independent review before figures are frozen.

## Evidence rule

A summary value is not a substitute for its raw source data. Do not mark a figure verified until its source file, run identifier and calculation can be traced.
