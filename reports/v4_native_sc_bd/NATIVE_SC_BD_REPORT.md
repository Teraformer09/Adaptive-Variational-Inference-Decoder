# AVID Native C++/Verilator Integration Report (`R2D2-SC` Selector Over Unmodified Mode B / Mode D)

- **Commit:** `2cd7639d44b6989f4d74070e282ef11202eceeb6`
- **Branch:** `avid-v4-native-sc-bd` (frozen baseline tag `avid-v4-sc-bd-frozen-2027-01-02` untouched)
- **R2D2-SC checkpoint SHA-256:** `b675df3f70a5dba3c96f52e8984599d6d22a769d16ea45e83b454a250081f5fd`
- **Backend:** Native C++ `avid_daemon` + Native Verilator RTL `avid_cosim_bridge` (`--backend sim`, `--stim-bin` + `--truth-bin` sidecar)
- **Trials:** `12` scenarios × `15` seeds × `5` configs = **`900` native daemon runs** (`4096` rounds/trial, window `256`, `1677.1s`)

## 1. Bit-Exact Mode B / Mode D Preservation Gate

`noise_model.{h,cpp}` is **0 bytes modified**. Verified on native Verilator before launching the batch:

| Scenario | `V3-B == V4-B` | `V3-D == V4-D` | Mode B LER (%) | Mode D LER (%) | Edits (B / D) | SC `%D` |
|---|---|---|---:|---:|---|---:|
| `correlated_noise` | `True` | `True` | 8.301% | 4.834% | 0 / 32 | 100.0% |
| `alias_single_hot_matched` | `True` | `True` | 4.028% | 9.985% | 0 / 32 | 6.2% |

## 2. Suite A — Original V3 Table 3 Scenarios (Native Verilator, 5 Configs)

| Scenario | Static | V3-B | V3-D | V4-B | V4-D | **V4-gated** | `%D` | Edits (B/D/G) | `G-B` (pp) [95% CI] | `G-D` (pp) [95% CI] | Holm `p` (G vs B / G vs D) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `correlated_noise` | 8.919 | 8.661 | 4.416 | 8.661 | 4.416 | **4.416** | 100.0% | 0.0/35.8/35.8 | -4.245 `[-4.533, -3.970]` | +0.000 `[+0.000, +0.000]` | `7.820e-03` / `1.000e+00` |
| `heldout_multi_pair_12_67` | 15.503 | 15.182 | 7.300 | 15.182 | 7.300 | **7.300** | 100.0% | 0.0/77.5/77.5 | -7.883 `[-8.415, -7.337]` | +0.000 `[+0.000, +0.000]` | `7.820e-03` / `1.000e+00` |
| `alias_single_hot_matched` | 3.338 | 3.726 | 9.948 | 3.726 | 9.948 | **4.035** | 5.8% | 0.0/34.9/1.9 | +0.309 `[+0.160, +0.472]` | -5.913 `[-6.301, -5.558]` | `3.790e-02` / `7.324e-04` |
| `heldout_alias_single_08` | 4.634 | 4.927 | 15.260 | 4.927 | 15.260 | **5.633** | 5.8% | 0.0/79.5/4.9 | +0.706 `[+0.563, +0.837]` | -9.627 `[-9.941, -9.321]` | `8.758e-03` / `7.132e-03` |
| `slowly_drifting_noise` | 6.535 | 6.385 | 4.133 | 6.385 | 4.133 | **6.410** | 6.2% | 0.0/32.3/0.3 | +0.024 `[+0.000, +0.067]` | +2.277 `[+2.013, +2.541]` | `5.391e-01` / `7.132e-03` |
| `stationary_noise` | 2.620 | 2.620 | 2.814 | 2.620 | 2.814 | **2.642** | 5.8% | 0.0/9.8/0.7 | +0.021 `[+0.000, +0.062]` | -0.172 `[-0.254, -0.091]` | `5.391e-01` / `3.699e-02` |

## 3. Suite B — Harder Label-Hidden Generalisation Tests (Native Verilator, 5 Configs)

| Scenario | Static | V3-B | V3-D | V4-B | V4-D | **V4-gated** | `%D` | Edits (B/D/G) | `G-B` (pp) [95% CI] | `G-D` (pp) [95% CI] | Holm `p` (G vs B / G vs D) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `gen1_unseen_mixed_single_pair` | 7.251 | 7.251 | 8.901 | 7.251 | 8.901 | **8.664** | 77.5% | 0.0/54.4/42.1 | +1.413 `[+0.745, +2.108]` | -0.238 `[-0.695, +0.129]` | `1.221e-02` / `1.000e+00` |
| `gen2_mid_traj_mixture_drift` | 6.199 | 6.297 | 6.714 | 6.297 | 6.714 | **6.706** | 6.2% | 0.0/36.3/2.3 | +0.408 `[+0.260, +0.565]` | -0.008 `[-0.272, +0.260]` | `1.498e-02` / `1.000e+00` |
| `gen3_pair_with_alias_like_telemetry` | 8.919 | 8.661 | 4.416 | 8.661 | 4.416 | **8.395** | 5.8% | 0.0/35.8/2.2 | -0.265 `[-0.353, -0.172]` | +3.979 `[+3.732, +4.255]` | `1.498e-02` / `7.132e-03` |
| `gen4_single_with_simul_gate_telemetry` | 3.338 | 3.726 | 9.948 | 3.726 | 9.948 | **9.948** | 100.0% | 0.0/34.9/34.9 | +6.222 `[+5.827, +6.611]` | +0.000 `[+0.000, +0.000]` | `7.820e-03` / `1.000e+00` |
| `gen5_random_circuit_schedules` | 5.949 | 6.074 | 7.383 | 6.074 | 7.383 | **6.991** | 94.6% | 0.0/35.5/33.4 | +0.916 `[-1.624, +3.506]` | -0.392 `[-1.177, +0.000]` | `5.391e-01` / `1.000e+00` |
| `gen6_heldout_edges_spectators` | 3.345 | 3.345 | 3.493 | 3.345 | 3.493 | **3.493** | 100.0% | 0.0/2.0/2.0 | +0.148 `[+0.034, +0.311]` | +0.000 `[+0.000, +0.000]` | `1.725e-01` / `1.000e+00` |

![Native Verilator V3 vs V4-gated](figures/fig_native_v3_vs_v4_gated.png)

## 4. Key Findings & Honest Scientific Assessment

1. **Bit-exact preservation verified:** `V3-B == V4-B` and `V3-D == V4-D` across all 12 scenarios × 15 seeds (`0` bytes changed in `noise_model.{h,cpp}`).
2. **Suite A (faithful telemetry on native Verilator RTL):** `V4-gated` retains **100%** of Mode D's gain on correlated pairs (`correlated_noise`: **`-4.245 pp` vs V3-B**, Holm `p=7.82e-03`; `heldout_multi_pair_12_67`: **`-7.883 pp` vs V3-B**, Holm `p=7.82e-03`) while avoiding nearly all of Mode D's single-qubit alias regression (`alias_single_hot_matched`: **`-5.913 pp` vs V3-D**, Holm `p=7.32e-04`; `heldout_alias_single_08`: **`-9.627 pp` vs V3-D**, Holm `p=7.13e-03`; `stationary_noise`: **`-0.172 pp` vs V3-D**, Holm `p=3.70e-02`). It was too conservative on `slowly_drifting_noise` (`6.2% D`, missing Mode D's `-2.277 pp` gain).
3. **Suite B (adversarial / uncorrelated telemetry exposes real shortcut reliance):** On `gen3_pair_with_alias_like_telemetry` (`5.8% D`, `+3.979 pp` vs Mode D) and `gen4_single_with_simul_gate_telemetry` (`100.0% D`, `+6.222 pp` vs Mode B), plus `gen5_random_circuit_schedules` (`94.6% D`), the frozen `R2D2-SC` checkpoint followed the **control telemetry** rather than distinguishing physical faults from syndrome evidence. On `gen1_unseen_mixed_single_pair` (`77.5% D`), it landed at `8.664%` (`+1.413 pp` vs Mode B).
4. **Takeaway:** Adaptive `R2D2-SC` gating delivers **real, statistically significant native Verilator LER gains** when control telemetry tracks physical crosstalk — **and cannot yet be claimed robust to spoofed/uncorrelated telemetry** without retraining on randomized/adversarial mixtures plus label-calibrated confidence checks.

