# WP4 Report: External Validation of AVID-DQ vs. Google Sycamore Surface-Code Dataset

- **Git Commit (`C_code`):** `801e23d02fdc10afd026da965e9505f6603cc2fd`
- **External Hardware Benchmark:** `Bauxitiego/surface-code-syndromes` (Zenodo `6804040`; `130` experiments, `1300000` held-out `test` shots across `d=3,5` and bases `X,Z`)
- **AVID-DQ Source (Read-Only):** `dataset/main/` (`393216` continuous shots across `96` trajectories)
- **Feature Alignment Spec:** [WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md](WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md)

## Test 1 — Detection-Event Distribution Equivalence
| Google Basis (`d=3`) | AVID Scenario | Google Bulk `p_det` | AVID `p_det` | 16-State JSD (bits) | Active-Count W1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `X` | `stationary` | 0.1436 | 0.0451 | 0.03064 | 0.10938 |
| `X` | `correlated` | 0.1436 | 0.0461 | 0.02983 | 0.10522 |
| `X` | `burst` | 0.1436 | 0.0464 | 0.03070 | 0.10425 |
| `X` | `drifting` | 0.1436 | 0.0463 | 0.03025 | 0.10448 |
| `Z` | `stationary` | 0.1444 | 0.0938 | 0.03111 | 0.07746 |
| `Z` | `correlated` | 0.1444 | 0.1802 | 0.07475 | 0.42278 |
| `Z` | `burst` | 0.1444 | 0.1156 | 0.03804 | 0.16458 |
| `Z` | `drifting` | 0.1444 | 0.1331 | 0.04835 | 0.23443 |

- **Plot:** [fig_wp4_t1_detection_distributions.png](../plots/fig_wp4_t1_detection_distributions.png)

## Test 2 — Spatial Correlation & Dependency Structure
| Google Basis (`d=3`) | AVID Scenario | Google max `|phi|` | AVID max `|phi|` | `|Phi|` Cosine Sim | Group `MMD^2` (`p`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `X` | `stationary` | 0.2149 | 0.2196 | 0.5555 | 1.6444 (`p=0.005`) |
| `X` | `correlated` | 0.2149 | 0.1999 | 0.5491 | 1.5380 (`p=0.005`) |
| `X` | `burst` | 0.2149 | 0.2011 | 0.5692 | 1.6955 (`p=0.005`) |
| `X` | `drifting` | 0.2149 | 0.1985 | 0.5644 | 1.6458 (`p=0.005`) |
| `Z` | `stationary` | 0.2098 | 0.2196 | 0.5522 | 1.6693 (`p=0.005`) |
| `Z` | `correlated` | 0.2098 | 0.1999 | 0.5486 | 1.5413 (`p=0.005`) |
| `Z` | `burst` | 0.2098 | 0.2011 | 0.5657 | 1.7115 (`p=0.005`) |
| `Z` | `drifting` | 0.2098 | 0.1985 | 0.5604 | 1.6457 (`p=0.005`) |

- **Limitation:** Detector correlations (`phi`, MI) capture statistical co-occurrence induced by multi-qubit circuits and drift, not direct physical `XX/XZ/ZZ` crosstalk.
- **Plot:** [fig_wp4_t2_spatial_correlations_and_mi.png](../plots/fig_wp4_t2_spatial_correlations_and_mi.png)

## Test 3 — Temporal Noise Dynamics (`r=25` Sequences)
| Series | Timesteps | Mean Bulk Rate | Boundary `t=0` / `t=R` | Lag-1 Shot ACF | Linear Drift Slope |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `google_d3_X_r25` | 26 | 0.1446 | 0.0565 / 0.0920 | 0.1091 | 0.00499 |
| `google_d3_Z_r25` | 26 | 0.1450 | 0.0575 / 0.0918 | 0.1235 | 0.00487 |
| `google_d5_X_r25` | 26 | 0.1627 | 0.0599 / 0.1095 | 0.1239 | 0.00697 |
| `google_d5_Z_r25` | 26 | 0.1630 | 0.0633 / 0.1060 | 0.1215 | 0.00731 |
| `avid_stationary_r25_block` | 25 | 0.0704 | 0.0731 / 0.0657 | 0.3923 | -0.00009 |
| `avid_correlated_r25_block` | 25 | 0.1147 | 0.1137 / 0.1140 | 0.3424 | -0.00182 |
| `avid_burst_r25_block` | 25 | 0.0814 | 0.0858 / 0.0774 | 0.3732 | -0.00003 |
| `avid_drifting_r25_block` | 25 | 0.0902 | 0.0890 / 0.0923 | 0.3704 | 0.00249 |

- **Plot:** [fig_wp4_t3_temporal_dynamics_and_acf.png](../plots/fig_wp4_t3_temporal_dynamics_and_acf.png)

## Test 4 — Logical Decoding Performance on Google Test Split
| Condition | Decoder | Coverage | Test LER (95% Wilson CI) | Rel vs PyMatching |
| :--- | :--- | ---: | :--- | ---: |
| `d=3 bX` | `static_majority_prior` | 100.0% | 39.609% [39.477%, 39.742%] | -37.86% |
| `d=3 bX` | `avid_eb_llr_compatible` | 100.0% | 39.829% [39.696%, 39.963%] | -38.62% |
| `d=3 bX` | `google_pymatching` | 100.0% | 28.732% [28.609%, 28.855%] | +0.00% |
| `d=3 bX` | `google_correlated_matching` | 100.0% | 27.056% [26.936%, 27.177%] | +5.83% |
| `d=3 bZ` | `static_majority_prior` | 100.0% | 39.871% [39.738%, 40.004%] | -40.05% |
| `d=3 bZ` | `avid_eb_llr_compatible` | 100.0% | 40.247% [40.114%, 40.381%] | -41.37% |
| `d=3 bZ` | `google_pymatching` | 100.0% | 28.470% [28.347%, 28.592%] | +0.00% |
| `d=3 bZ` | `google_correlated_matching` | 100.0% | 26.450% [26.330%, 26.570%] | +7.09% |
| `d=5 bX` | `static_majority_prior` | 100.0% | 44.252% [43.982%, 44.522%] | -50.73% |
| `d=5 bX` | `avid_eb_llr_compatible` | 100.0% | 44.685% [44.415%, 44.955%] | -52.21% |
| `d=5 bX` | `google_pymatching` | 100.0% | 29.358% [29.111%, 29.606%] | +0.00% |
| `d=5 bX` | `google_correlated_matching` | 100.0% | 26.656% [26.416%, 26.897%] | +9.20% |
| `d=5 bZ` | `static_majority_prior` | 100.0% | 43.549% [43.279%, 43.818%] | -53.68% |
| `d=5 bZ` | `avid_eb_llr_compatible` | 100.0% | 43.910% [43.640%, 44.180%] | -54.96% |
| `d=5 bZ` | `google_pymatching` | 100.0% | 28.337% [28.093%, 28.582%] | +0.00% |
| `d=5 bZ` | `google_correlated_matching` | 100.0% | 25.620% [25.383%, 25.858%] | +9.59% |

- **`d=3, r=1` 16-State Boundary Floor:** `bZ` `H(L|S)=0.294458` bits (`Bayes Floor=7.775%` vs `PyMatching=1.808%`), `bX` `H(L|S)=0.314702` bits (`Bayes Floor=8.320%` vs `PyMatching=1.710%`).
- **Plot:** [fig_wp4_t4_decoder_ler_comparison.png](../plots/fig_wp4_t4_decoder_ler_comparison.png)

## Test 5 — Cross-Condition Generalization & Bidirectional `AVID-DQ <-> Google` Transfer
| Transfer Task | Transfer LER | In-Domain LER | Transfer Gap | Transfer ECE |
| :--- | ---: | ---: | ---: | ---: |
| `google_d3_to_google_d5` | 52.882% | 44.296% | +8.585 pp | 0.3567 |
| `google_bZ_to_google_bX` | 41.657% | 41.530% | +0.127 pp | 0.0404 |
| `google_bX_to_google_bZ` | 41.721% | 41.739% | -0.019 pp | 0.0404 |
| `google_d3_centers_35_53_to_57_75` | 40.619% | 40.856% | -0.237 pp | 0.0528 |
| `google_short_r1to11_to_long_r13to25` | 48.343% | 48.344% | -0.001 pp | 0.0993 |
| `avid_dq_train_to_google_d3_test` | 39.849% | 40.308% | -0.459 pp | 0.1511 |
| `avid_dq_train_to_google_d5_test` | 45.280% | 44.296% | +0.984 pp | 0.1998 |
| `google_d3_train_to_avid_dq_test` | 47.336% | 46.255% | +1.081 pp | 0.4613 |

- **Plot:** [fig_wp4_t5_cross_condition_transfer.png](../plots/fig_wp4_t5_cross_condition_transfer.png)

## Mandatory Scientific Limitations
1. Detector correlations (`phi`, MI) do not establish direct physical `XX`, `XZ`, or `ZZ` qubit crosstalk.
2. Google Sycamore hardware runs do not contain controlled labels corresponding to AVID-DQ synthetic burst or drift regimes.
3. Google shots are grouped by experimental configuration (`130` experiments), not `96` independent trajectories.
4. Multi-round circuit-level `d=3` and `d=5` Google streams cannot be fed raw into `d=3` single-round `Obs-82`; all cross-condition comparisons operate on derived compatible detection projections (`D_8`, `CompatVec-12`, and `AVID-EB-LLR`).
