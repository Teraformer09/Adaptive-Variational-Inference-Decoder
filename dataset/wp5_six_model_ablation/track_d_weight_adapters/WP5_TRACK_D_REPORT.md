# WP5 Track D — Same-Job Weight-Adaptation Ablation Scoreboard

- **Protocol:** [WP5_TRACK_D_PROTOCOL.md](WP5_TRACK_D_PROTOCOL.md)
- **Shared Job:** `syndrome window history → 9 continuous Q7.8 LLR weights → FIXED Q7.8 Min-Sum BP + OSD-0`
- **Shared Streams:** `12` disjoint seeds (`51000..51011`) × `16` epochs × `256` rounds = **`49,152` rounds/regime** (**`245,760` total test rounds**)
- **Runtime:** `2003.9s` | **Boundary:** Simulation only (`d=3` code-capacity noise, pure-NumPy implementations).

## 1. End-to-End Z-LER (%) — Identical `Q7.8 BP + OSD-0` Hardware Decoder

| Weight Adapter | `stationary` | `unseen_pairs` | `migrating_pair` | `abrupt_burst` | Mean (4 Non-Alias) | `alias_flip_z3` | Mean (All 5) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_true_theta_q78` | 1.353% | 3.636% | 2.513% | 2.374% | **2.469%** | 2.041% | 2.383% |
| `static_q78` | 1.353% | 14.832% | 8.577% | 8.030% | **8.198%** | 2.041% | 6.967% |
| `adapter_mlp` | 1.353% | 16.876% | 8.673% | 8.809% | **8.928%** | 5.611% | 8.264% |
| `adapter_lstm` | 1.353% | 17.147% | 8.744% | 8.901% | **9.036%** | 5.817% | 8.392% |
| `adapter_transformer` | 1.353% | 21.338% | 10.858% | 11.188% | **11.184%** | 2.273% | 9.402% |
| `adapter_gnn` | 1.353% | 15.767% | 8.557% | 8.510% | **8.547%** | 2.433% | 7.324% |
| `layer3_fit_proj` | 1.353% | 3.650% | 5.404% | 2.448% | **3.214%** | 9.414% | 4.454% |
| `r2d2_v2_frozen_82d` | 1.353% | 3.658% | 6.344% | 7.597% | **4.738%** | 9.296% | 5.650% |
| `r2d2_arm3_5stage` | 1.353% | 4.633% | 7.066% | 3.680% | **4.183%** | 5.865% | 4.519% |
| `layer3_fit_proj+hybrid_ab256` | 1.361% | 11.576% | 8.604% | 7.454% | **7.249%** | 2.100% | 6.219% |
| `r2d2_arm3+hybrid_ab256` | 1.355% | 11.677% | 8.367% | 7.369% | **7.192%** | 2.087% | 6.171% |

## 2. Direct Weight-Adaptation Accuracy — Q7.8 LLR RMSE vs `oracle_true_theta_q78` *(Lower = Better)*

| Weight Adapter | `stationary` | `unseen_pairs` | `migrating_pair` | `abrupt_burst` | Mean (4 Non-Alias) | `alias_flip_z3` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_true_theta_q78` | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 |
| `static_q78` | 106.0 | 557.6 | 401.4 | 401.4 | **366.6** | 235.2 |
| `adapter_mlp` | 46.4 | 580.5 | 357.7 | 412.6 | **349.3** | 319.8 |
| `adapter_lstm` | 46.4 | 616.8 | 373.3 | 432.5 | **367.2** | 367.1 |
| `adapter_transformer` | 61.6 | 764.3 | 423.0 | 545.2 | **448.5** | 170.1 |
| `adapter_gnn` | 30.0 | 553.6 | 299.9 | 391.6 | **318.8** | 249.3 |
| `layer3_fit_proj` | 136.2 | 267.0 | 293.1 | 225.6 | **230.5** | 369.6 |
| `r2d2_v2_frozen_82d` | 163.8 | 271.8 | 330.8 | 384.9 | **287.8** | 399.2 |
| `r2d2_arm3_5stage` | 162.5 | 308.1 | 352.1 | 271.2 | **273.5** | 314.2 |
| `layer3_fit_proj+hybrid_ab256` | 172.2 | 437.4 | 444.8 | 380.6 | **358.8** | 261.0 |
| `r2d2_arm3+hybrid_ab256` | 199.8 | 441.1 | 436.3 | 381.7 | **364.7** | 245.2 |

## 3. Paired Bootstrap 95% CIs (`r2d2_arm3_5stage − adapter`, negative = R2D2 better)

| Regime | Comparison | Δ (pp) | 95% CI (pp) | Wilcoxon `p` |
| :--- | :--- | ---: | :--- | ---: |
| `in_dist_stationary` | `r2d2_arm3_5stage - adapter_mlp` | +0.000 | `[+0.000, +0.000]` | 1 |
| `in_dist_stationary` | `r2d2_arm3_5stage - adapter_lstm` | +0.000 | `[+0.000, +0.000]` | 1 |
| `in_dist_stationary` | `r2d2_arm3_5stage - adapter_transformer` | +0.000 | `[+0.000, +0.000]` | 1 |
| `in_dist_stationary` | `r2d2_arm3_5stage - adapter_gnn` | +0.000 | `[+0.000, +0.000]` | 1 |
| `in_dist_stationary` | `r2d2_arm3_5stage - layer3_fit_proj` | +0.000 | `[+0.000, +0.000]` | 1 |
| `unseen_pairs_12_67` | `r2d2_arm3_5stage - adapter_mlp` | -12.243 | `[-12.845, -11.671]` | 0.000488 |
| `unseen_pairs_12_67` | `r2d2_arm3_5stage - adapter_lstm` | -12.514 | `[-13.220, -11.888]` | 0.000488 |
| `unseen_pairs_12_67` | `r2d2_arm3_5stage - adapter_transformer` | -16.705 | `[-17.280, -16.111]` | 0.000488 |
| `unseen_pairs_12_67` | `r2d2_arm3_5stage - adapter_gnn` | -11.134 | `[-11.644, -10.716]` | 0.000488 |
| `unseen_pairs_12_67` | `r2d2_arm3_5stage - layer3_fit_proj` | +0.983 | `[+0.669, +1.303]` | 0.000488 |
| `migrating_pair` | `r2d2_arm3_5stage - adapter_mlp` | -1.607 | `[-1.929, -1.275]` | 0.000488 |
| `migrating_pair` | `r2d2_arm3_5stage - adapter_lstm` | -1.678 | `[-2.079, -1.190]` | 0.000977 |
| `migrating_pair` | `r2d2_arm3_5stage - adapter_transformer` | -3.792 | `[-4.270, -3.291]` | 0.000488 |
| `migrating_pair` | `r2d2_arm3_5stage - adapter_gnn` | -1.491 | `[-2.298, -0.727]` | 0.009277 |
| `migrating_pair` | `r2d2_arm3_5stage - layer3_fit_proj` | +1.662 | `[+1.409, +1.926]` | 0.000488 |
| `abrupt_burst_12_67` | `r2d2_arm3_5stage - adapter_mlp` | -5.130 | `[-5.489, -4.750]` | 0.000488 |
| `abrupt_burst_12_67` | `r2d2_arm3_5stage - adapter_lstm` | -5.221 | `[-5.712, -4.736]` | 0.000488 |
| `abrupt_burst_12_67` | `r2d2_arm3_5stage - adapter_transformer` | -7.508 | `[-8.011, -6.963]` | 0.000488 |
| `abrupt_burst_12_67` | `r2d2_arm3_5stage - adapter_gnn` | -4.831 | `[-5.301, -4.328]` | 0.000488 |
| `abrupt_burst_12_67` | `r2d2_arm3_5stage - layer3_fit_proj` | +1.232 | `[+0.886, +1.598]` | 0.000488 |
| `alias_flip_z3` | `r2d2_arm3_5stage - adapter_mlp` | +0.254 | `[-0.507, +1.013]` | 0.5693 |
| `alias_flip_z3` | `r2d2_arm3_5stage - adapter_lstm` | +0.049 | `[-0.880, +0.884]` | 0.791 |
| `alias_flip_z3` | `r2d2_arm3_5stage - adapter_transformer` | +3.593 | `[+3.203, +4.022]` | 0.000488 |
| `alias_flip_z3` | `r2d2_arm3_5stage - adapter_gnn` | +3.432 | `[+2.932, +3.991]` | 0.000488 |
| `alias_flip_z3` | `r2d2_arm3_5stage - layer3_fit_proj` | -3.548 | `[-4.007, -3.109]` | 0.000488 |
