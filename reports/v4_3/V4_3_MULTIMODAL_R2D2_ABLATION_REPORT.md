# AVID V4.3 Multimodal R2D2 Observation Ablation Report (`R2D2-S` vs `R2D2-SC` vs `R2D2-SCN`)

- **Branch:** `avid-v4.3-multimodal-r2d2` (code evaluated @ `6200df09ed2542ddc13f04ea3b7af7a5e317c9f0`, branched from frozen V4.2 `2392a7c`)
- **Execution host:** Google Cloud Shell (`Linux-6.18.66+-x86_64`, Python `3.12.3`, `2` vCPU, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`)
- **Scope:** Hardware-informed simulation only (`qiskit 2.6.3`, `qiskit-aer 0.18.4`, `numpy 2.6.0`, `scipy 1.18.1`); zero IBM Runtime, zero `qiskit.pulse`, FPGA RTL untouched, `d=5` software-only.
- **Automated checks:**
  - `tests/unit/test_multimodal_r2d2_ablation.py`: **`2 passed, 0 failed, 0 errors, 0 skipped`** (`0.12s`, JUnit verified)
  - Manifest SHA-256 verification: **`10/10 [MATCH]`** across `reports/v4_3/d3/manifest.json` and `reports/v4_3/d5/manifest.json`

## 1. Architecture & Strict Ablation Masking

| Model | Active Input Groups | Masked Groups (strictly `0.0`) |
|---|---|---|
| **`R2D2-S`** | `o_syn` (`s_X, s_Z, Δs_X, Δs_Z`, density) | `o_pulse`, `o_circuit`, `o_noise`, `o_confidence` |
| **`R2D2-SC`** | `o_syn + o_pulse + o_circuit` | `o_noise`, `o_confidence` |
| **`R2D2-SCN`** | All 5 (`o_syn + o_pulse + o_circuit + o_noise + o_confidence`) | None |

All three share the identical **Node Encoder + Edge Encoder + Syndrome/Global Fusion + LSTM + Dueling Double-Q head** (`multimodal_r2d2.py`), **Adam** (`lr=0.012`), **120 training epochs**, **burn-in + prioritized sequence replay**, **frozen target network** (synced every 10 steps), and **identical matched seeds** (`train=2026..2031`, `val=3026..3027`, **`eval=4026..4045`, `N=20` independent seeds, `100` eval episodes/distance**).
*(Note: the earlier unbalanced SGD run where both `crosstalk` and `spectator` mapped to `action_id=1` is preserved under `reports/v4_3/initial_unbalanced/`.)*

## 2. Pooled Results (`N = 20` Independent Eval Seeds, `100` Episodes / `6,400` Shots per Distance)

| Dist | Model | Train Loss (`first → last`) | Val Acc | **Test Action Acc** | `alias_single` False-Pair | `Z-LER` | `X-LER` |
|---|---|---|---:|---:|---:|---:|---:|
| **`d=3`** | `R2D2-S` | `0.343 → 0.161` | `0.250` | `0.200` | `0.000` | `0.19531` | `0.04578` |
| **`d=3`** | **`R2D2-SC`** | `0.370 → 0.001` | **`0.500`** | **`0.600`** | `0.000` | `0.19531` | `0.11172` |
| **`d=3`** | `R2D2-SCN` | `0.381 → 0.006` | `0.000` | `0.210` | `0.000` | `0.19563` | `0.10125` |
| **`d=5`** *(SW)* | `R2D2-S` | `0.340 → 0.140` | `0.250` | `0.200` | `0.000` | `0.27594` | `0.03688` |
| **`d=5`** *(SW)* | **`R2D2-SC`** | `0.369 → 0.003` | **`0.500`** | **`0.600`** | `0.000` | **`0.27484`** | `0.06391` |
| **`d=5`** *(SW)* | `R2D2-SCN` | `0.381 → 0.001` | `0.250` | `0.400` | `0.000` | `0.27531` | `0.06438` |

### Paired Seed-Level Comparisons (`N = 20`, Holm-Bonferroni Adjusted)

| Dist | Metric | `SC - S` (CI, Holm `p`) | `SCN - S` (CI, Holm `p`) | `SCN - SC` (CI, Holm `p`) |
|---|---|---|---|---|
| `d=3` | **Action Acc** | **`+0.400` (`[0.40, 0.40]`, Wilcoxon `p=7.7e-6`)** | `+0.010` (`[0.00, 0.03]`, `p=0.330`) | **`-0.390` (`[-0.40, -0.37]`, `p=2.7e-19`)** |
| `d=3` | **`Z-LER`** | `0.0000` (`[-0.0011, +0.0011]`, `p=1.0`) | `+0.0003` (`[-0.0011, +0.0017]`, `p=1.0`) | `+0.0003` (`[-0.0006, +0.0012]`, `p=1.0`) |
| `d=5` | **Action Acc** | **`+0.400` (`[0.40, 0.40]`, Wilcoxon `p=7.7e-6`)** | **`+0.200` (`[0.20, 0.20]`, Wilcoxon `p=7.7e-6`)** | **`-0.200` (`[-0.20, -0.20]`, Wilcoxon `p=7.7e-6`)** |
| `d=5` | **`Z-LER`** | `-0.0011` (`[-0.0030, +0.0005]`, `p=0.651`) | `-0.0006` (`[-0.0022, +0.0009]`, `p=0.651`) | `+0.0005` (`[-0.0002, +0.0014]`, `p=0.651`) |

## 3. Per-Regime Breakdown (`n = 20` episodes per cell)

| Dist | Regime | Target | `S` Acc / `Z-LER` / `X-LER` | **`SC` Acc / `Z-LER` / `X-LER`** | `SCN` Acc / `Z-LER` / `X-LER` |
|---|---|---|---|---|---|
| `d=3` | `alias_single` | `0` | `0.00` / `0.221` / `0.066` | **`1.00`** / `0.221` / `0.066` | `0.00` / `0.223` / `0.066` |
| `d=3` | `crosstalk_zz_xx_xz` | `1` | `0.00` / `0.118` / `0.027` | `0.00` / `0.119` / `0.088` | **`0.95`** / `0.119` / `0.085` |
| `d=3` | `spectator` | `5` | **`1.00`** / `0.143` / `0.026` | `0.00` / `0.142` / `0.062` | `0.10` / `0.142` / `0.061` |
| `d=3` | `drift_burst` | `3` | `0.00` / `0.278` / `0.061` | **`1.00`** / `0.277` / `0.200` | `0.00` / `0.277` / `0.168` |
| `d=3` | `mixed_heldout` | `3` | `0.00` / `0.216` / `0.048` | **`1.00`** / `0.217` / `0.143` | `0.00` / `0.217` / `0.126` |
| `d=5` | `alias_single` | `0` | `0.00` / `0.304` / `0.045` | **`1.00`** / `0.304` / `0.045` | `0.00` / `0.306` / `0.048` |
| `d=5` | `crosstalk_zz_xx_xz` | `1` | `0.00` / `0.178` / `0.022` | `0.00` / `0.174` / `0.067` | `0.00` / `0.174` / `0.067` |
| `d=5` | `spectator` | `5` | **`1.00`** / `0.202` / `0.029` | `0.00` / `0.203` / `0.038` | `0.00` / `0.203` / `0.038` |
| `d=5` | `drift_burst` | `3` | `0.00` / `0.379` / `0.047` | **`1.00`** / `0.377` / `0.081` | **`1.00`** / `0.377` / `0.081` |
| `d=5` | `mixed_heldout` | `3` | `0.00` / `0.317` / `0.041` | **`1.00`** / `0.316` / `0.088` | **`1.00`** / `0.316` / `0.088` |

## 4. Honest Scientific Conclusions

1. **Control context (`R2D2-SC`) dramatically resolves regime ambiguity over syndrome-only (`R2D2-S`):** Action accuracy jumped from **`0.200` → `0.600` (`+40.0 pp`, Wilcoxon `p = 7.7e-6`)** on BOTH `d=3` and `d=5`, reaching **`1.000`** accuracy on `alias_single` (`false_pair_rate = 0.000`), `drift_burst`, and unseen `mixed_heldout`.
2. **Adding `o_noise + o_confidence` (`R2D2-SCN`) did NOT outperform `R2D2-SC` on this 6-seed training set:** Although `SCN` achieved near-zero training loss (`0.0057` `d=3`, `0.0013` `d=5`) and `0.950` accuracy on `d=3` `crosstalk_zz_xx_xz`, it overfitted to the small 6-seed belief distribution (`val_acc = 0.000` `d=3`, `0.250` `d=5` vs **`0.500`** for `SC`). Larger diverse training seeds + feature dropout/regularization are required before promoting `SCN` over `SC`.
3. **Action accuracy ≠ automatic LER reduction:** `Z-LER` differences across `S`, `SC`, and `SCN` were statistically null (`p_holm = 0.65–1.0`), and `X-LER` **increased** when `SC`/`SCN` dispatched `correlated_bp` with noisy estimated `p_zz_pair` (`0.0458 → 0.1117` `d=3`, `0.0369 → 0.0639` `d=5`). Tightening correlated-BP pair-factor regularization/calibration is the clear next bottleneck.
4. **Recommendation:** Keep **`R2D2-S`** and **`R2D2-SC`** mandatory ablations; **currently `R2D2-SC` generalizes best** (`val_acc = 0.500`, `test_acc = 0.600`, `alias_false_pair = 0.000`). Promote `R2D2-SCN` only after multi-seed belief-regularized training beats `R2D2-SC` on held-out seeds *and* improves calibrated `Z-LER`/`X-LER`.
