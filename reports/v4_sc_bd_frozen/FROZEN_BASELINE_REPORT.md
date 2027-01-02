# AVID V4 Frozen Baseline Report (`R2D2-SC` Default + Integrated Mode B / Mode D)

- **Frozen Branch:** `avid-v4-sc-bd-frozen`
- **Frozen Tag:** `avid-v4-sc-bd-frozen-2027-01-02`
- **Frozen Commit:** `f326616b4464215e5977c8a94849c7028f992a1e`
- **Default observation mode:** `SC` (`R2D2-SC`)
- **Default pair-projection mode:** `gated_BD` (V3 Mode B `project_pairs=False` and Mode D `project_pairs=True` gated by `R2D2-SC` action)
- **R2D2-SC checkpoint SHA-256:** `b675df3f70a5dba3c96f52e8984599d6d22a769d16ea45e83b454a250081f5fd`
- **Seeds:** `N = 100` (`30` original V3 seeds `124815..124844` + `70` new seeds `200001..200070`), `128` shots/seed, `3` rounds (`elapsed_seconds = 69.62`)
- **GCS Host:** `Linux-6.18.66+-x86_64-with-glibc2.39` (`Python 3.12.3`, `2` vCPU, hostname `cs-198042033213-default`)
- **GCS Verification Suite (JUnit):** `tests=158`, `failures=0`, `errors=0`, `skipped=0` (`time=43.867s`, timestamp `2027-01-02T11:01:55.259552+00:00`)

## 1. Merged Baseline PR Provenance

All 5 open PRs were merged prior to freezing `avid-v4-sc-bd-frozen-2027-01-02` (`0` open PRs remaining at freeze time):

| PR | Branch -> Target | Merge SHA | Notes |
|---|---|---|---|
| `#49` | `Teraformer09/layer1-noise-stimulus` -> `AVID_EPJ_Patches` | `09a5f6c` | Pre-merge: `rtl-regression`, `reproducibility`, `validate` green; `avid-dq-suite` & `software-tests` red |
| `#50` | `Dheena-3/week4-records` -> `AVID_EPJ_Patches` | `16b854c` | Pre-merge: `rtl-regression`, `reproducibility`, `validate` green; `avid-dq-suite` & `software-tests` red |
| `#51` | `Teraformer09/avid-v4-completion` -> `avid-v4-control-informed` | `b6ea40e` | V4.1 completion (`207/207` items done) |
| `#52` | `Teraformer09/avid-v4.2-adaptive-decoder` -> `avid-v4-completion` | `63b4ff1` | V4.2 adaptive decoder & matched Modes A–I |
| `#53` | `Teraformer09/avid-v4.3-multimodal-r2d2` -> `avid-v4.2-adaptive-decoder` | `2adadfd` | V4.3 multimodal `R2D2-S/SC/SCN` ablation |

Branch integration commit `f6dca65` merged `origin/AVID_EPJ_Patches` (`16b854c`) into `avid-v4-sc-bd-frozen`, followed by frozen baseline commit `f326616` (`avid-v4-sc-bd-frozen-2027-01-02`).

## 2. Frozen `N = 100` Seed Benchmark Results (Software Replay)

| Scenario | Static | Mode B (`proj=off`) | Mode D (`proj=on`) | **SC Gated B/D** | % Chose D | Edits (B/D/Gated) | False-Pair (D→Gated) | `Gated - D` | Holm `p` |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `stationary_noise` | 0.0572 | 0.0575 | 0.0548 | **0.0575** | 0% | 0.0/0.9/0.0 | 0.23→0.00 | +0.0027 (-5.0%) | 2.359e-01 |
| `correlated_noise` | 0.0447 | 0.0452 | 0.1668 | **0.1668** | 100% | 0.0/4.0/4.0 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |
| `heldout_multi_pair_12_67` | 0.2542 | 0.2521 | 0.2544 | **0.2544** | 100% | 0.0/2.0/2.0 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |
| `alias_single_hot_matched` | 0.2073 | 0.2079 | 0.0512 | **0.2079** | 0% | 0.0/4.0/0.0 | 1.00→0.00 | +0.1566 (-305.6%) | 3.625e-17 |
| `heldout_alias_single_08` | 0.0466 | 0.0491 | 0.0552 | **0.0491** | 0% | 0.0/2.0/0.0 | 1.00→0.00 | -0.0060 (+10.9%) | 2.264e-06 |
| `slowly_drifting_noise` | 0.0951 | 0.1037 | 0.1206 | **0.1037** | 0% | 0.0/4.0/0.0 | 0.00→0.00 | -0.0169 (+14.0%) | 1.532e-07 |
| `zz_crosstalk` | 0.1833 | 0.1899 | 0.1899 | **0.1899** | 100% | 0.0/4.0/4.0 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |
| `xx_crosstalk` | 0.1646 | 0.1705 | 0.1702 | **0.1702** | 100% | 0.0/0.0/0.0 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |
| `xz_crosstalk` | 0.1657 | 0.1659 | 0.1681 | **0.1681** | 100% | 0.0/3.4/3.4 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |
| `spectator_burst_mixed` | 0.1894 | 0.1924 | 0.1518 | **0.1518** | 100% | 0.0/3.7/3.7 | 0.00→0.00 | +0.0000 (+0.0%) | 1.000e+00 |

![AVID V4 Frozen Baseline Comparison](figures/fig_v4_sc_bd_frozen_comparison.png)

*Note on SciPy Wilcoxon warnings:* For the 5 scenarios where `SC Gated B/D` chose Mode D on 100% of seeds, `Gated - D == 0.0` identically across all 100 seeds, yielding `wilcoxon_p_raw = NaN` and `wilcoxon_p_holm = 1.0`.

## 3. Key Findings & Native V3 Table 3 Comparison Caveat

1. **Perfect Regime Gating by Default `R2D2-SC`:** Across all 10 scenarios (`1,000` trajectory evaluations), `R2D2-SC` selected **Mode D on 100%** of correlated/crosstalk/spectator scenarios (`correlated_noise`, `heldout_multi_pair_12_67`, `zz_crosstalk`, `xx_crosstalk`, `xz_crosstalk`, `spectator_burst_mixed`) and **Mode B (0 pair edits) on 100%** of stationary/alias/drift scenarios (`stationary_noise`, `alias_single_hot_matched`, `heldout_alias_single_08`, `slowly_drifting_noise`).
2. **False-Pair Elimination:** Gating cut false-pair projection rate from **`1.00 -> 0.00`** on both `alias_single_hot_matched` and `heldout_alias_single_08`, and from **`0.23 -> 0.00`** on `stationary_noise`.
3. **Important Distinction vs. Native C++/Verilator V3 Table 3:** `verilator` was not installed on the GCS VM used for this run, so Mode B / Mode D / Gated B/D above execute through the software-level `[[9,1,3]]` greedy projection proxy (`avid/layer2/adaptation/v3_pair_projection.py`). In that simplified proxy, lowering weights on `(u,v)=(4,5)` hurts `correlated_noise` (`0.1668` vs `0.0452`) and helps `alias_single_hot_matched` (`0.0512` vs `0.2079`) — **the opposite sign of the native C++/Verilator V3 RTL engine**. For physical LER comparisons of Mode B vs. Mode D, always cite the archived native Verilator V3 Table 3 results (`reports/v3_evidence_report/data/project_pairs_summary_6rows.csv`):

| Scenario | Label | Seeds | Static LER (%) | Mode B LER (%) | Mode D LER (%) | `D - B` (pp) | 95% CI (pp) | Mode B/D Edits |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `correlated_noise` | Hot pair | 30 | 8.7728 | 8.6361 | 4.4588 | **-4.1772** | `[-4.3579, -4.0014]` | 0.00 / 35.13 |
| `heldout_multi_pair_12_67` | Held-out pairs | 30 | 15.6958 | 15.4720 | 6.9515 | **-8.5205** | `[-8.9233, -8.0851]` | 0.00 / 78.37 |
| `alias_single_hot_matched` | Matched single | 30 | 3.2463 | 3.4090 | 9.8592 | **+6.4502** | `[+6.2068, +6.6862]` | 0.00 / 36.20 |
| `heldout_alias_single_08` | Held-out single | 30 | 4.4938 | 4.7445 | 15.2425 | **+10.4980** | `[+10.2596, +10.7153]` | 0.00 / 76.97 |
| `slowly_drifting_noise` | Slow drift | 30 | 6.4478 | 6.2907 | 4.1040 | **-2.1867** | `[-2.3820, -1.9954]` | 0.00 / 31.00 |
| `stationary_noise` | Stationary | 30 | 2.5122 | 2.5122 | 2.6058 | **+0.0936** | `[+0.0521, +0.1530]` | 0.00 / 4.83 |

*(Because `R2D2-SC` gates 100% of alias/stationary scenarios to Mode B and 100% of correlated/pair scenarios to Mode D, coupling this frozen gating layer directly to the native C++/Verilator binary is the recommended follow-up run when Verilator is available.)*
