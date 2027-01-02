# AVID V4.2 Final Validation Report (GCS Verified)

- **Branch:** `avid-v4.2-adaptive-decoder` (code commit `f5482f4b4312a4ab2b88ac186d2abb001b6ae0b5`)
- **Frozen baseline:** V4.1 `avid-v4-completion` @ `506cdf1` (untouched)
- **Execution host:** Google Cloud Shell (`Linux-6.18.66+-x86_64`, Python `3.12.3`, `2` vCPU)
- **Scope:** Simulation only (`qiskit 2.6.3`, `qiskit-aer 0.18.4`, `scipy 1.18.1`, `numpy 2.6.0`); no IBM Runtime, no `qiskit.pulse`, FPGA fast-path RTL untouched, `d=5` software-only.

## 1. Automated Verification Summary (Zero Skips)

| Check | Result |
|---|---|
| `scripts/validate_code_profiles.py --all` | `d=3` `919034df...` (`ranks=(4,4)` `[PASS]`), `d=5` `9ac66365...` (`ranks=(12,12)` `[PASS]`) |
| V4.2 Unit + Integration + System Pytest Suite | **`154 passed, 0 failed, 0 errors, 0 skipped`** (`33.67s`, JUnit verified) |
| Manifest SHA-256 verification (`d=3` & `d=5`) | **`8/8 [MATCH]`** (`summary.json`, `trajectories.jsonl`, `attribution.json`, `r2d2_checkpoint.json`) |

## 2. Matched Modes `A–I` Results (`N = 20` Independent Eval Seeds, `60` Episodes/Distance)

### Z-LER & X-LER Means Across All 9 Modes

| Mode | `d=3` `Z-LER` | `d=3` `X-LER` | `d=5` `Z-LER` *(SW-only)* | `d=5` `X-LER` *(SW-only)* |
|---|---:|---:|---:|---:|
| `A_static` | `0.17500` | `0.04531` | `0.24323` | `0.03099` |
| `B_syndrome_only` | `0.16510` | `0.03594` | `0.24792` | `0.03099` |
| `C_control_only` | `0.17500` | `0.04531` | `0.24323` | `0.03099` |
| `D_joint_std` | `0.16510` | `0.03594` | `0.24740` | `0.03021` |
| `E_oracle` *(uniform-pair bound caveat)* | `0.17500` | `0.16016` | `0.24297` | `0.29583` |
| `F_heuristic_corr` | `0.16510` | `0.04609` | `0.24740` | `0.02839` |
| `G_r2d2_corr` | **`0.16484`** | `0.05286` | `0.24714` | **`0.02578`** |
| `H_joint_corr` | **`0.16484`** | `0.05286` | `0.24714` | **`0.02578`** |
| `I_joint_std_paired` | `0.16510` | `0.03594` | `0.24740` | `0.03021` |

### Paired Seed-Level Statistical Comparisons (`Z-LER`, `N = 20`)

| Distance | Comparison | Mean Diff (`b - a`) | Bootstrap 95% CI | Paired `t` | Raw `p` | Holm `p` | Wilcoxon `p` |
|---|---|---:|---|---:|---:|---:|---:|
| **`d=3`** | **`H_minus_A`** | **`-0.01016`** | **`[-0.01719, -0.00339]`** | **`-2.907`** | **`0.00903`** | **`0.04516`** | **`0.01341`** |
| `d=3` | `H_minus_I` | `-0.00026` | `[-0.00078, 0.00000]` | `-1.000` | `0.32988` | `1.00000` | `0.31731` |
| `d=3` | `D_minus_B` | `0.00000` | `[0.00000, 0.00000]` | `0.000` | `1.00000` | `1.00000` | `1.00000` |
| `d=3` | `G_minus_F` | `-0.00026` | `[-0.00078, 0.00000]` | `-1.000` | `0.32988` | `1.00000` | `0.31731` |
| `d=5` | `H_minus_A` | `+0.00391` | `[-0.00286, +0.01198]` | `+1.005` | `0.32766` | `1.00000` | `0.84724` |
| `d=5` | `H_minus_I` | `-0.00026` | `[-0.00104, +0.00052]` | `-0.567` | `0.57703` | `1.00000` | `0.59298` |
| `d=5` | `D_minus_B` | `-0.00052` | `[-0.00130, 0.00000]` | `-1.453` | `0.16255` | `0.81275` | `0.17971` |
| `d=5` | `E_minus_A` | `-0.00026` | `[-0.00078, 0.00000]` | `-1.000` | `0.32988` | `1.00000` | `0.31731` |

- **TOST equivalence (`H_joint_corr` vs `I_joint_std_paired`, margin `±0.02`):** `equivalent = true` on both `d=3` (`p_tost = 1.46e-25`) and `d=5` (`p_tost = 6.49e-21`).
- **Power analysis (`target_effect = 0.02`, `alpha = 0.05/5`, power `0.80`):** `8` independent seeds required for `d=3`, `9` for `d=5` (`N=20` satisfies both).

## 3. Mechanism Attribution Comparison (V4.1 → V4.2)

| Distance | Estimator | V4.1 False-Pair Rate | **V4.2 False-Pair Rate** | V4.2 Accuracy |
|---|---|---:|---:|---:|
| `d=3` | `B_syndrome_only` | `0.000` | `0.150` | `0.483` |
| `d=3` | `C_control_only` | `1.000` | `1.000` | `0.333` |
| `d=3` | **`D_joint`** | `1.000` | **`0.150`** *(↓ 0.850)* | `0.483` |
| `d=3` | **`G_r2d2`** | `1.000` (`D_r2d2`) | **`0.000`** *(predicts `R_S`)* | `0.333` |
| `d=5` | `B_syndrome_only` | `0.000` | `0.000` | `0.433` |
| `d=5` | `C_control_only` | `1.000` | `1.000` | `0.333` |
| `d=5` | **`D_joint`** | `1.000` | **`0.000`** *(↓ 1.000)* | `0.433` |
| `d=5` | **`G_r2d2`** | `1.000` (`D_r2d2`) | **`0.000`** *(predicts `R_S`)* | `0.333` |

## 4. Layer Latency Profile (GCS `x86_64`, 2 vCPU, `n = 60` episodes)

| Layer | `d=3` Median (p95) ms | `d=5` Median (p95) ms |
|---|---:|---:|
| `feature_extraction` | `1.23` (`2.27`) | `1.47` (`1.87`) |
| `estimator_B_C_D` | `12.59` (`20.52`) | `15.45` (`22.18`) |
| `r2d2_inference` | `3.02` (`6.12`) | `5.88` (`7.46`) |
| `shadow_commit` | `0.98` (`1.89`) | `1.69` (`2.31`) |
| `decode_all_9_modes` (64 shots × 9 modes) | `543.15` (`1205.21`) | `2344.30` (`4583.86`) |

## 5. Honest Scientific Conclusions & Open Limitations

1. **V4.2 broke the V4.1 uniform-weight tie:** On `d=3`, spatial `NoiseBelief` + `correlated_bp` (`H_joint_corr`) reduced `Z-LER` from `0.17500` (`A_static`) to `0.16484` (**`-1.02 pp`, 95% CI `[-1.72, -0.34] pp`, Holm `p = 0.0452`**).
2. **Primary gain came from spatial projection, not pair-factor BP alone:** `H_joint_corr` and `I_joint_std_paired` were TOST-equivalent within `±0.02` (`-0.026 pp` difference) on both `d=3` and `d=5`.
3. **False pair attribution fixed in joint mode:** `D_joint` false-pair rate dropped from `1.000` (V4.1) to **`0.150` (`d=3`)** and **`0.000` (`d=5`)**. Control-only (`C`) still over-predicts `R_P` (`1.000`) when raw overlap/jitter triggers its threshold.
4. **Honest `d=5` and R2D2 caveats:** On `d=5` (software-only), `H_joint_corr` `Z-LER` (`0.24714`) was `+0.39 pp` above `A_static` (`0.24323`, n.s., Holm `p = 1.0`), though `X-LER` improved (`0.03099 → 0.02578`). R2D2 training loss rose (`0.159 → 0.210` `d=3`, `0.159 → 0.205` `d=5`) under the small 4-seed / 25-step budget and collapsed to `R_S` (`val_acc = 0.333`). `E_oracle` uniformly applied `pulse_mean_infidelity * 0.5` across all registry edges, inflating `E_oracle` `X-LER` (`0.160` `d=3`, `0.296` `d=5`); a true per-edge oracle is a follow-up item.
5. **Artifacts & hashes:** Verified `[MATCH]` in `reports/v4_2/d3/manifest.json` and `reports/v4_2/d5/manifest.json`.
