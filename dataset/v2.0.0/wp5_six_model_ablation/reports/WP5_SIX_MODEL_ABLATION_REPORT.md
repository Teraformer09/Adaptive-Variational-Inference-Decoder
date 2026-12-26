# WP5 Six-Model Ablation Report (Google Sycamore `d=3` & AVID-DQ)

- **Git Commit:** `801e23d02fdc10afd026da965e9505f6603cc2fd` | **Google Held-Out `d=3` Shots:** `52,000` (`26,000 X + 26,000 Z`, `104` experiments, 2-Fold Center-Grouped) | **Peak RSS:** `1819.8 MB`

## 1. Track A — Google Sycamore `d=3` Supervised Decoders vs Non-Neural Baselines
| Model | Category | LER | Exp-Clustered 95% CI | X LER | Z LER | Brier | ECE | Worst Exp LER | Params | Latency (`ms/shot`) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google_pymatching` | Non-Neural Baseline | 28.504% | 25.948%-31.060% | 28.608% | 28.400% | 0.2850 | 0.2850 | 47.400% | 0 | N/A |
| `google_correlated_matching` | Non-Neural Baseline | 26.804% | 24.379%-29.229% | 27.188% | 26.419% | 0.2680 | 0.2680 | 43.000% | 0 | N/A |
| `avid_eb_llr_compatible` | Non-Neural Adaptive Baseline | 45.398% | 43.279%-47.517% | 45.750% | 45.046% | 0.2997 | 0.2089 | 58.400% | 2,912 | N/A |
| `static_majority_prior` | Non-Neural Static Baseline | 40.538% | 38.046%-43.031% | 40.431% | 40.646% | 0.2266 | 0.0166 | 57.600% | 26 | N/A |
| `mlp` | Supervised Neural Decoder | 40.133% | 37.710%-42.556% | 39.827% | 40.438% | 0.2240 | 0.0149 | 55.200% | 89,089 | 0.0069 |
| `lstm` | Supervised Neural Decoder | 40.152% | 37.744%-42.560% | 39.904% | 40.400% | 0.2212 | 0.0163 | 55.800% | 25,249 | 0.0584 |
| `st_transformer` | Supervised Neural Decoder | 40.002% | 37.594%-42.409% | 39.565% | 40.438% | 0.2248 | 0.0072 | 55.200% | 16,298 | 0.5170 |
| `gnn` | Supervised Neural Decoder | 39.894% | 37.500%-42.288% | 39.404% | 40.385% | 0.2245 | 0.0108 | 55.600% | 9,025 | 0.3252 |
| `google_tensor_network` | Non-Neural Baseline (Unavailable in HF Parquet) | `N/A` (`0% cov`) | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | 0 | `N/A` |

## 2. Track A — RL Adaptive Controllers (`DQN` & `R2D2`, Evaluated Separately)
| Policy | Held-Out OOF LER | X LER | Z LER | Brier | ECE | Sim Mean LER | Sim Reward | Switch Rate | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dqn` | 45.398% | 45.750% | 45.046% | 0.2997 | 0.2089 | 43.250% | 8.20 | 0.000 | 21,175 |
| `r2d2` | 45.398% | 45.750% | 45.046% | 0.2997 | 0.2089 | 42.350% | 6.64 | 0.021 | 41,207 |

## 3. Track B1 — AVID-DQ Supervised Decoding (`131,072` Held-Out Shots, `32` Test Trajectories)
| Model | Overall Z LER | Stationary | Correlated | Burst | Drifting | Brier | ECE | Params | Latency (`ms/shot`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `avid_dq_static_lut_z` | 6.943% | 3.058% | 16.534% | 3.861% | 4.318% | 0.0694 | 0.0694 | 16 | 0.0001 |
| `mlp` | 7.808% | 4.620% | 14.389% | 5.603% | 6.619% | 0.0720 | 0.0120 | 74,818 | 0.0061 |
| `lstm` | 7.808% | 4.620% | 14.389% | 5.603% | 6.619% | 0.0721 | 0.0143 | 25,682 | 0.0388 |
| `st_transformer` | 7.808% | 4.620% | 14.389% | 5.603% | 6.619% | 0.0723 | 0.0167 | 16,131 | 0.3090 |
| `gnn` | 7.808% | 4.620% | 14.389% | 5.603% | 6.619% | 0.0722 | 0.0157 | 9,098 | 0.2089 |

## 4. Track B2 — AVID-DQ Closed-Loop Adaptive Control (`Q7.8 BP + OSD-0`, `32` Test Trajectories = `131,072` QEC Rounds)
| Controller | Closed-Loop Z LER | Rel. vs Static | Stationary | Correlated | Burst | Drifting | Mean Ep Reward | Wilcoxon `p` vs Static | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_prior_k3` | 8.747% | +0.00% | 2.640% | 10.306% | 11.209% | 10.834% | 6.39 | 1.00e+00 | 0 |
| `avid_eb_heuristic` | 8.663% | +0.96% | 3.638% | 10.083% | 10.644% | 10.287% | -5.47 | 4.99e-01 | 3 |
| `dqn_trained` | 8.747% | +0.00% | 2.640% | 10.306% | 11.209% | 10.834% | 6.39 | 1.00e+00 | 27,319 |
| `r2d2_trained` | 8.747% | +0.00% | 2.640% | 10.306% | 11.209% | 10.834% | 6.39 | 1.00e+00 | 45,303 |
| `r2d2_v2_frozen_82d` | 8.660% | +0.99% | 2.640% | 10.226% | 11.014% | 10.761% | 5.31 | 1.47e-03 | 38,672 |

- **RL Recurrent Value Test:** Trajectory-paired Wilcoxon `R2D2 (trained) vs DQN` `p = 1.000e+00`; `R2D2 V2 Frozen (82-D) vs DQN` `p = 1.467e-03`.
- **Key Takeaway:** Does AVID's statistical adaptation layer add value over static control? Track B2 measures direct closed-loop LER and reward gains under calibrated non-stationary noise, while Track A quantifies how much topological supervised decoders (`ST-Transformer`, `GNN`, `LSTM`, `MLP`) close the `PyMatching`/`Correlated-Matching` gap when fed exact spatial-temporal detector matrices rather than 12-D summary features.
- **Figures:** [Track A LER & Calibration](../plots/fig_wp5_track_a_google_ler_and_calibration.png) | [Track A Per-Experiment & Rounds](../plots/fig_wp5_track_a_per_experiment_and_rounds.png) | [Track B AVID-DQ Supervised & Control](../plots/fig_wp5_track_b_avid_dq_supervised_and_control.png) | [Pareto Efficiency](../plots/fig_wp5_pareto_efficiency_latency_params.png)
