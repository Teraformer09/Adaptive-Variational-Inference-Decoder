# Task 26 — Results Summary

## Experiment
Shared-trajectory decoder comparison

- Total rounds recorded in source JSON: 8000
- Number of seeds: 4
- Source:
  Benchmark-Eval/V1_Seven_Stage_Noise_Validation/decoder_evaluation/shared_trajectory_decoder_comparison.json

## Mean logical error rates

| Decoder | Mean LER | 95% CI |
|---|---:|---:|
| Memoryless joint DP projection | 0.251000 | [0.231972, 0.270028] |
| Recurrent AVID R2D2 | 0.247875 | [0.229821, 0.265929] |
| Oracle BP and coset | 0.191625 | [0.157893, 0.225357] |

## Preliminary finding

Recurrent AVID R2D2 achieved a 1.245% lower mean LER than memoryless joint DP projection.

The confidence intervals overlap. Statistical significance has not been established.

Oracle BP and coset is reported separately as an oracle reference, not an operational decoder.

## Remaining evidence required

- Hot-pair results
- Hot-single results
- Calibrated decoder results
- Calibration overhead
- Scenario-specific confidence intervals
- Native and Verilator matched-run evidence

## Experimental timebase assumption

The experiment uses a timebase of 1 round = 1 microsecond (us).

| Burst length (rounds) | Duration (ms) |
|---:|---:|
| 60 | 0.06 |
| 600 | 0.6 |
| 5000 | 5 |
| 20000 | 20 |
| 50000 | 50 |

## Experimental timebase assumption

The experiment uses a timebase of 1 round = 1 microsecond (us).

| Burst length (rounds) | Duration (ms) |
|---:|---:|
| 60 | 0.06 |
| 600 | 0.6 |
| 5000 | 5 |
| 20000 | 20 |
| 50000 | 50 |

## V2 — Held-out burst comparison (window 256)

Source: upstream/AVID_EPJ_Patches, verification/sachin/roadmap/results/tables.md

| Burst rounds | Mode | Static LER (%) | Mode LER (%) | Change in burst | Post-burst excess / 1000 rounds | Tracked |
|---:|---|---:|---:|---:|---:|---|
| 5000 | joint_dp_proj | 8.97 | 4.47 | -50.2% [-52.5, -48.0] | +0.93 | yes |
| 5000 | avid_r2d2 | 8.97 | 4.58 | -49.0% [-52.4, -44.5] | +0.47 | yes |

The inspected table did not return matching rows for 20,000 or 50,000 rounds. These results are not reported here.

## V2 — R3F 50,000-round comparison

Source: upstream/AVID_EPJ_Patches, verification/sachin/roadmap/results/summary.json

| Window | Burst rounds | Delay | Mode | Mode LER (%) | Relative change (%) | Lower bound (%) | Upper bound (%) | Commits | Tracked |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1024 | 50000 | 5000 | joint_dp_proj | 4.6530 | -47.1154 | -47.6701 | -46.4751 | 50.0 | yes |
| 1024 | 50000 | 5000 | avid_r2d2 | 4.6176 | -47.5177 | -48.1418 | -46.9123 | 52.9 | yes |

Both configurations are marked tracked in the source summary. The relative-change bounds are reproduced as reported.

## V2 roadmap validation counts

Source: upstream/AVID_EPJ_Patches, verification/sachin/roadmap/results/summary.json

| Validation stage | Runs | Failures |
|---|---:|---:|
| R3 | 900 | 0 |
| R3F | 600 | 0 |

Combined R3 and R3F: 1,500 reported runs and zero reported failures.
These counts do not independently establish completion of every V2 acceptance criterion.

## V2 — RTL/HAL provenance evidence

Source: verification/sachin/roadmap/provenance/long_heldout_alias_single_08.json

| Metric | Recorded value |
|---|---:|
| HAL syndrome packets | 400000 |
| HAL rejected transactions | 0 |
| Final RTL cycle | 8862510 |
| Commit requests | 1563 |
| Commit acknowledgements | 1563 |
| Active bank checksum before | 0x03541DF0 |
| Active bank checksum after | 0x03541DF0 |

The recorded evidence shows zero rejected HAL transactions, matching commit request and acknowledgement counts, and an unchanged active bank checksum. This does not independently establish decoder performance or complete safety-protocol validation.

## V2 — RTL build provenance

Source: verification/sachin/roadmap/provenance/rtl_build_provenance.json

| Build detail | Recorded value |
|---|---|
| Verilator version | Verilator 5.054 |
| Build date | 2026-11-01 |
| Host C++ compiler | Apple clang 17.0.0 |
| Generated Verilator header SHA-256 | 823c3d816024ad6c33d8e4d9ed17b8cfbf5c132dde0fe9b0b718ab336048857c |

The generated header hash is recorded as build-provenance evidence. The complete Verilator flags should be retained from the source JSON.

## V2 — Held-out multi-pair avid_r2d2 comparison

Source: upstream/AVID_EPJ_Patches, verification/sachin/roadmap/results/tables.md
Evaluation: 50 seeds; static baseline 15.35%; labels-off baseline 7.14%; Bayes-optimal reference 5.17%.

| Arm | Mean LER (%) | Change vs labels off (%) | Interval | Change vs static (%) | Interval | Veto at hot syndrome |
|---|---:|---:|---|---:|---|---:|
| L256 | 6.42 | -10.1 | [-12.5, -7.7] | -58.2 | [-59.9, -56.3] | 0.00 |
| L512 | 6.28 | -12.0 | [-14.1, -9.9] | -59.1 | [-60.5, -57.5] | 0.00 |
| L1024 | 6.25 | -12.4 | [-14.5, -10.4] | -59.3 | [-60.8, -57.7] | 0.00 |
| unlab256 | 6.96 | -2.6 | [-4.9, -0.1] | -54.7 | [-56.8, -52.6] | not reported |
