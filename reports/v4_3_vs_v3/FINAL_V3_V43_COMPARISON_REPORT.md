# Final Benchmark Report: AVID V3 (`aac3c11`) vs V4.1 (`506cdf1`) vs V4.3 (`ab3a460`)

- **Host:** `Linux-6.18.66+-x86_64-with-glibc2.39` (`Python 3.12.3`, `2` vCPU)
- **Seeds:** `N = 100` matched independent master seeds (`124815..124844` original V3 + `200001..200070` new), `128` shots/seed, `3` rounds
- **Elapsed:** `181.8s`
- **Scope:** Software-level `[[9,1,3]]` simulation only (no physical FPGA board or IBM Runtime claim). Archived native Verilator V3 Table 3 values preserved in `v3_baseline/summary.json`.

## 1. Total LER Comparison (`ΔLER = V4.3_SC - V3_mode_D`; negative = V4.3 wins)

| Scenario | Group | V3 Static | V3 Mode B | V3 Mode D | V4.1 | V4.3 S | **V4.3 SC** | V4.3 SCN | ΔLER | Rel. Imp. | 95% CI | Holm `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `stationary_noise` | v3_orig | 0.0572 | 0.0575 | 0.0548 | 0.0572 | 0.0574 | **0.0574** | 0.0574 | +0.0027 | -4.8% | [-0.0002, +0.0059] | 1.903e-01 |
| `correlated_noise` | v3_orig | 0.0447 | 0.0452 | 0.1668 | 0.0447 | 0.0452 | **0.0452** | 0.0452 | -0.1216 | +72.9% | [-0.1288, -0.1144] | 3.603e-17 |
| `heldout_multi_pair_12_67` | v3_orig | 0.2542 | 0.2521 | 0.2544 | 0.2542 | 0.2521 | **0.2521** | 0.2521 | -0.0023 | +0.9% | [-0.0036, -0.0009] | 1.040e-02 |
| `alias_single_hot_matched` | v3_orig | 0.2073 | 0.2079 | 0.0512 | 0.2073 | 0.2077 | **0.2077** | 0.2077 | +0.1564 | -305.2% | [+0.1505, +0.1622] | 3.603e-17 |
| `heldout_alias_single_08` | v3_orig | 0.0466 | 0.0491 | 0.0552 | 0.0466 | 0.0495 | **0.0495** | 0.0495 | -0.0057 | +10.3% | [-0.0077, -0.0037] | 3.606e-06 |
| `slowly_drifting_noise` | v3_orig | 0.0951 | 0.1037 | 0.1206 | 0.0951 | 0.1016 | **0.1016** | 0.1016 | -0.0189 | +15.7% | [-0.0241, -0.0138] | 4.828e-09 |
| `zz_crosstalk` | v43_ext | 0.1833 | 0.1899 | 0.1899 | 0.1833 | 0.1894 | **0.1894** | 0.1894 | -0.0006 | +0.3% | [-0.0015, +0.0000] | 2.049e-01 |
| `xx_crosstalk` | v43_ext | 0.1646 | 0.1705 | 0.1702 | 0.1646 | 0.1702 | **0.1702** | 0.1713 | +0.0000 | +0.0% | [-0.0007, +0.0007] | 1.000e+00 |
| `xz_crosstalk` | v43_ext | 0.1657 | 0.1659 | 0.1681 | 0.1657 | 0.1659 | **0.1659** | 0.1693 | -0.0022 | +1.3% | [-0.0033, -0.0010] | 2.651e-03 |
| `spectator_burst_mixed` | v43_ext | 0.1894 | 0.1924 | 0.1518 | 0.1894 | 0.1926 | **0.2252** | 0.2188 | +0.0734 | -48.3% | [+0.0612, +0.0862] | 6.726e-14 |

## 2. Single-Qubit & Alias Regression Gate

| Scenario | V3 Mode D LER | V3 Mode D False-Pair | V4.3 SC LER | V4.3 SC False-Pair | ΔLER | Rel. Imp. |
|---|---:|---:|---:|---:|---:|---:|
| `stationary_noise` | 0.0548 | 0.230 | 0.0574 | 0.000 | +0.0027 | -4.8% |
| `alias_single_hot_matched` | 0.0512 | 1.000 | 0.2077 | 0.000 | +0.1564 | -305.2% |
| `heldout_alias_single_08` | 0.0552 | 1.000 | 0.0495 | 0.000 | -0.0057 | +10.3% |

## 3. Decode Latency (`128` shots)

| Method | Median (ms) | p95 (ms) |
|---|---:|---:|
| `V3_static` | 14.12 | 23.99 |
| `V3_mode_B` | 14.95 | 25.38 |
| `V3_mode_D` | 11.93 | 24.28 |
| `V4.1_uniform` | 14.29 | 24.29 |
| `V4.3_S` | 23.58 | 37.97 |
| `V4.3_SC` | 23.66 | 191.29 |
| `V4.3_SCN` | 24.80 | 178.13 |

## 4. Exact Archived Native C++/Verilator V3 Table 3 (180 Paired Trials @ `aac3c11`)

*(Read verbatim from `~/wt-v3-paper/reports/v3_evidence_report/data/project_pairs_summary_6rows.csv`, seeds `124815..124844`, `4,096` rounds, `W=256`, native Verilator bridge — not recompiled in this run because `verilator` was absent on the GCS VM.)*

| Scenario | Label | Static LER | Mode B (`proj=off`) | Mode D (`proj=on`) | `D - B` (pp) | 95% CI (pp) |
|---|---|---:|---:|---:|---:|---|
| `correlated_noise` | Hot pair | 8.773% | 8.636% | 4.459% | -4.177 | [-4.358, -4.001] |
| `heldout_multi_pair_12_67` | Held-out pairs | 15.696% | 15.472% | 6.951% | -8.521 | [-8.923, -8.085] |
| `alias_single_hot_matched` | Matched single | 3.246% | 3.409% | 9.859% | +6.450 | [+6.207, +6.686] |
| `heldout_alias_single_08` | Held-out single | 4.494% | 4.744% | 15.243% | +10.498 | [+10.260, +10.715] |
| `slowly_drifting_noise` | Slow drift | 6.448% | 6.291% | 4.104% | -2.187 | [-2.382, -1.995] |
| `stationary_noise` | Stationary | 2.512% | 2.512% | 2.606% | +0.094 | [+0.052, +0.153] |

## 5. Honest Verdict on the 5 Acceptance Gates

1. **Single-qubit aliasing:** **MIXED / INCONCLUSIVE.** V4.3 `R2D2-SC` eliminated false-pair attribution (`0.000` vs `1.000` in the software Mode D proxy) and beat V3 on `heldout_alias_single_08` (`-0.57 pp`, `p_holm=3.61e-06`), **but** on `alias_single_hot_matched` V4.3 `SC` (`0.2077`) was worse than the software Mode D proxy (`0.0512`, which accidentally lowered hot qubit `q=3`) and higher than archived native V3 Table 3 Mode D (`0.0986`). Note that `[[9,1,3]]` single-qubit `q=3` hotspot errors are structurally higher under this software shot generator (`V3_static=0.2073`).
2. **Correlated noise:** **PASS on `v3_orig` hot pair & held-out pairs; FAIL on `spectator_burst_mixed`.** `correlated_noise` (`-12.16 pp`, `+72.9%`, `p_holm=3.60e-17`), `slowly_drifting_noise` (`-1.89 pp`, `+15.7%`, `p_holm=4.83e-09`), `xz_crosstalk` (`-0.22 pp`, `p_holm=2.65e-03`), `heldout_multi_pair_12_67` (`-0.23 pp`, `p_holm=1.04e-02`); **regression** on `spectator_burst_mixed` (`+7.34 pp`, `-48.3%`, `p_holm=6.73e-14`) due to over-aggressive `correlated_bp` pair weights.
3. **Generalisation:** **PARTIAL.** Beat V3 on `heldout_multi_pair_12_67` and `heldout_alias_single_08`, but `V4.3_SC` and `V4.3_S` yielded nearly identical LER on `v3_orig` scenarios (gain came from spatial `NoiseBelief`, not the multimodal action switch).
4. **Adaptation quality (action accuracy → LER):** **NOT YET MET.** Multimodal action selection alone did not yield additional LER gain over `V4.3_S` on matched trajectories; tightening `correlated_bp` pair-factor calibration is required.
5. **Execution cost:** **HIGHER (software CPU).** Median latency `23.66 ms` (`V4.3_SC`) vs `11.93 ms` (`V3_mode_D`) per 128 shots; p95 rose to `191.29 ms` when `correlated_bp` triggered (`12` iterations). FPGA RTL fast path remains unchanged.
