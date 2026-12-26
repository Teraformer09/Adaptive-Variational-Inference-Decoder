# WP5 Track C — OOD Distribution-Shift & Zero-Retrain Adaptation Scoreboard

- **Protocol:** [WP5_TRACK_C_PROTOCOL_AND_SIGNIFICANCE.md](WP5_TRACK_C_PROTOCOL_AND_SIGNIFICANCE.md)
- **Shared Streams:** `20` disjoint seeds (`41000..41019`) × `16` epochs × `256` rounds = **`81,920` rounds/shift** (**`327,680` total rounds**)
- **Runtime:** `3231.4s` | **Boundary:** Simulation only (`d=3` code-capacity, pure-NumPy supervised counterparts + exact `sup_source_bayes_lut` ceiling).

## Shift: `unseen_pairs` *(source: `correlated_45`, oracle floor: `3.328%`)*

| Model | Category | Test Labels | Z-LER (%) | Regret vs Oracle (pp) | `arm3 − model` (pp, 95% CI) | Wilcoxon `p` |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: |
| `oracle_test_bayes_floor` | Oracle Ceiling | oracle | 3.328% | +0.000 | +0.074 [+0.000, +0.206] | 0.1797 |
| `static_lut_z` | Static Baseline | 0 | 14.683% | +11.355 | -11.281 [-11.533, -11.000] | 8.8e-05 |
| `sup_source_bayes_lut` | Frozen Supervised | 0 (196k src) | 18.234% | +14.906 | -14.832 [-15.095, -14.556] | 8.8e-05 |
| `sup_mlp_numpy` | Frozen Supervised | 0 (196k src) | 18.243% | +14.916 | -14.842 [-15.106, -14.563] | 8.8e-05 |
| `sup_gnn_numpy` | Frozen Supervised | 0 (196k src) | 13.292% | +9.965 | -9.891 [-10.151, -9.637] | 8.8e-05 |
| `sup_lstm_numpy` | Frozen Supervised | 0 (196k src) | 13.430% | +10.103 | -10.028 [-10.287, -9.781] | 8.8e-05 |
| `sup_attn_numpy` | Frozen Supervised | 0 (196k src) | 18.624% | +15.297 | -15.223 [-15.508, -14.934] | 8.8e-05 |
| `avid_eb_heuristic` | Online Adaptive | 0 | 3.374% | +0.046 | +0.028 [+0.000, +0.083] | 0.3173 |
| `joint_dp_proj` | Online Adaptive | 0 | 3.501% | +0.173 | -0.099 [-0.201, -0.022] | 0.06789 |
| `r2d2_v2_frozen_82d` | Online Adaptive | 0 | 3.582% | +0.254 | -0.180 [-0.320, -0.057] | 0.02771 |
| `r2d2_arm0_dense` | Online Adaptive | 0 | 3.398% | +0.070 | +0.004 [+0.000, +0.011] | 0.3173 |
| `r2d2_arm3_5stage` | Online Adaptive | 0 | 3.402% | +0.074 | +0.000 [+0.000, +0.000] | 1 |
| `joint_dp_proj+hybrid_ab256` | Calibrated Adaptive | 256 | 11.622% | +8.295 | -8.221 [-9.661, -6.697] | 0.000132 |
| `r2d2_arm3+hybrid_ab256` | Calibrated Adaptive | 256 | 11.608% | +8.280 | -8.206 [-9.653, -6.686] | 0.000132 |

## Shift: `alias_flip` *(source: `correlated_45`, oracle floor: `2.020%`)*

| Model | Category | Test Labels | Z-LER (%) | Regret vs Oracle (pp) | `arm3 − model` (pp, 95% CI) | Wilcoxon `p` |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: |
| `oracle_test_bayes_floor` | Oracle Ceiling | oracle | 2.020% | +0.000 | +7.538 [+7.373, +7.701] | 8.8e-05 |
| `static_lut_z` | Static Baseline | 0 | 2.017% | -0.004 | +7.542 [+7.378, +7.704] | 2e-06 |
| `sup_source_bayes_lut` | Frozen Supervised | 0 (196k src) | 9.597% | +7.577 | -0.039 [-0.085, -0.000] | 0.2866 |
| `sup_mlp_numpy` | Frozen Supervised | 0 (196k src) | 9.595% | +7.574 | -0.037 [-0.083, +0.003] | 0.421 |
| `sup_gnn_numpy` | Frozen Supervised | 0 (196k src) | 10.455% | +8.435 | -0.897 [-0.970, -0.822] | 8.8e-05 |
| `sup_lstm_numpy` | Frozen Supervised | 0 (196k src) | 10.057% | +8.037 | -0.499 [-0.572, -0.426] | 8.8e-05 |
| `sup_attn_numpy` | Frozen Supervised | 0 (196k src) | 9.602% | +7.582 | -0.044 [-0.091, -0.004] | 0.182 |
| `avid_eb_heuristic` | Online Adaptive | 0 | 9.583% | +7.562 | -0.024 [-0.061, +0.002] | 0.2235 |
| `joint_dp_proj` | Online Adaptive | 0 | 9.543% | +7.523 | +0.015 [+0.002, +0.031] | 0.06501 |
| `r2d2_v2_frozen_82d` | Online Adaptive | 0 | 9.414% | +7.394 | +0.144 [+0.034, +0.266] | 0.06378 |
| `r2d2_arm0_dense` | Online Adaptive | 0 | 9.571% | +7.550 | -0.013 [-0.031, +0.001] | 0.1732 |
| `r2d2_arm3_5stage` | Online Adaptive | 0 | 9.558% | +7.538 | +0.000 [+0.000, +0.000] | 1 |
| `joint_dp_proj+hybrid_ab256` | Calibrated Adaptive | 256 | 2.094% | +0.073 | +7.465 [+7.287, +7.642] | 2e-06 |
| `r2d2_arm3+hybrid_ab256` | Calibrated Adaptive | 256 | 2.094% | +0.073 | +7.465 [+7.287, +7.642] | 2e-06 |

## Shift: `abrupt_burst` *(source: `stationary`, oracle floor: `2.294%`)*

| Model | Category | Test Labels | Z-LER (%) | Regret vs Oracle (pp) | `arm3 − model` (pp, 95% CI) | Wilcoxon `p` |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: |
| `oracle_test_bayes_floor` | Oracle Ceiling | oracle | 2.294% | +0.000 | +5.555 [+5.447, +5.659] | 8.8e-05 |
| `static_lut_z` | Static Baseline | 0 | 7.848% | +5.554 | +0.001 [+0.000, +0.004] | 0.3173 |
| `sup_source_bayes_lut` | Frozen Supervised | 0 (196k src) | 7.686% | +5.392 | +0.164 [+0.133, +0.194] | 8.7e-05 |
| `sup_mlp_numpy` | Frozen Supervised | 0 (196k src) | 7.559% | +5.265 | +0.291 [+0.223, +0.358] | 8.8e-05 |
| `sup_gnn_numpy` | Frozen Supervised | 0 (196k src) | 8.470% | +6.177 | -0.621 [-0.825, -0.427] | 0.000203 |
| `sup_lstm_numpy` | Frozen Supervised | 0 (196k src) | 6.431% | +4.137 | +1.418 [+1.274, +1.556] | 8.8e-05 |
| `sup_attn_numpy` | Frozen Supervised | 0 (196k src) | 5.720% | +3.427 | +2.129 [+2.024, +2.234] | 8.8e-05 |
| `avid_eb_heuristic` | Online Adaptive | 0 | 2.299% | +0.005 | +5.551 [+5.442, +5.654] | 8.8e-05 |
| `joint_dp_proj` | Online Adaptive | 0 | 2.313% | +0.020 | +5.536 [+5.430, +5.642] | 8.8e-05 |
| `r2d2_v2_frozen_82d` | Online Adaptive | 0 | 7.717% | +5.424 | +0.132 [+0.000, +0.317] | 0.1797 |
| `r2d2_arm0_dense` | Online Adaptive | 0 | 7.814% | +5.520 | +0.035 [+0.000, +0.077] | 0.1088 |
| `r2d2_arm3_5stage` | Online Adaptive | 0 | 7.849% | +5.555 | +0.000 [+0.000, +0.000] | 1 |
| `joint_dp_proj+hybrid_ab256` | Calibrated Adaptive | 256 | 7.201% | +4.907 | +0.648 [+0.138, +1.326] | 0.01776 |
| `r2d2_arm3+hybrid_ab256` | Calibrated Adaptive | 256 | 8.048% | +5.754 | -0.199 [-0.513, +0.002] | 0.285 |

### `abrupt_burst` Per-Phase Breakdown (Prefix `Ep 0–3` | Burst `Ep 4–11` | Recovery `Ep 12–15`)

| Model | Prefix (%) | Burst (%) | Recovery (%) |
| :--- | ---: | ---: | ---: |
| `oracle_test_bayes_floor` | 1.318% | 3.303% | 1.250% |
| `static_lut_z` | 1.313% | 14.412% | 1.255% |
| `sup_source_bayes_lut` | 1.313% | 14.082% | 1.265% |
| `sup_mlp_numpy` | 1.367% | 13.762% | 1.343% |
| `sup_gnn_numpy` | 3.218% | 13.757% | 3.149% |
| `sup_lstm_numpy` | 2.109% | 10.735% | 2.144% |
| `sup_attn_numpy` | 1.694% | 9.678% | 1.831% |
| `avid_eb_heuristic` | 1.313% | 3.313% | 1.255% |
| `joint_dp_proj` | 1.313% | 3.342% | 1.255% |
| `r2d2_v2_frozen_82d` | 1.313% | 14.150% | 1.255% |
| `r2d2_arm0_dense` | 1.313% | 14.343% | 1.255% |
| `r2d2_arm3_5stage` | 1.313% | 14.414% | 1.255% |
| `joint_dp_proj+hybrid_ab256` | 1.313% | 13.118% | 1.255% |
| `r2d2_arm3+hybrid_ab256` | 1.362% | 14.771% | 1.289% |

## Shift: `migrating_pair` *(source: `correlated_45`, oracle floor: `2.313%`)*

| Model | Category | Test Labels | Z-LER (%) | Regret vs Oracle (pp) | `arm3 − model` (pp, 95% CI) | Wilcoxon `p` |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: |
| `oracle_test_bayes_floor` | Oracle Ceiling | oracle | 2.313% | +0.000 | +2.855 [+2.507, +3.237] | 2e-06 |
| `static_lut_z` | Static Baseline | 0 | 8.453% | +6.140 | -3.285 [-3.605, -2.956] | 8.8e-05 |
| `sup_source_bayes_lut` | Frozen Supervised | 0 (196k src) | 9.603% | +7.290 | -4.435 [-4.761, -4.091] | 2e-06 |
| `sup_mlp_numpy` | Frozen Supervised | 0 (196k src) | 9.603% | +7.290 | -4.435 [-4.760, -4.092] | 2e-06 |
| `sup_gnn_numpy` | Frozen Supervised | 0 (196k src) | 8.707% | +6.394 | -3.539 [-3.888, -3.172] | 8.8e-05 |
| `sup_lstm_numpy` | Frozen Supervised | 0 (196k src) | 8.340% | +6.027 | -3.172 [-3.514, -2.805] | 8.8e-05 |
| `sup_attn_numpy` | Frozen Supervised | 0 (196k src) | 9.580% | +7.267 | -4.412 [-4.742, -4.069] | 8.8e-05 |
| `avid_eb_heuristic` | Online Adaptive | 0 | 5.118% | +2.805 | +0.050 [-0.088, +0.200] | 0.6008 |
| `joint_dp_proj` | Online Adaptive | 0 | 5.361% | +3.048 | -0.193 [-0.281, -0.097] | 0.002814 |
| `r2d2_v2_frozen_82d` | Online Adaptive | 0 | 6.522% | +4.209 | -1.354 [-1.557, -1.152] | 2e-06 |
| `r2d2_arm0_dense` | Online Adaptive | 0 | 5.160% | +2.846 | +0.009 [-0.011, +0.030] | 0.4652 |
| `r2d2_arm3_5stage` | Online Adaptive | 0 | 5.168% | +2.855 | +0.000 [+0.000, +0.000] | 1 |
| `joint_dp_proj+hybrid_ab256` | Calibrated Adaptive | 256 | 8.857% | +6.544 | -3.689 [-3.998, -3.385] | 2e-06 |
| `r2d2_arm3+hybrid_ab256` | Calibrated Adaptive | 256 | 8.914% | +6.601 | -3.746 [-4.056, -3.442] | 2e-06 |

