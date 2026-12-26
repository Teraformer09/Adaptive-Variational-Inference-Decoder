# WP4 Feature Mapping & Executability Audit: AVID-DQ vs. Google Sycamore Surface Code (`Bauxitiego/surface-code-syndromes`)

## 1. Schema Contrast & Fundamental Measurement Gap
| Dimension | AVID-DQ (`dataset/main/`) | Google Sycamore (`Bauxitiego/surface-code-syndromes`, Zenodo `6804040`) |
| :--- | :--- | :--- |
| Code geometry | Rotated `[[9,1,3]]` (`d=3`), both `X` and `Z` checks recorded simultaneously | Rotated surface code `d=3` (`4` centers: `3_5, 5_3, 5_7, 7_5`) & `d=5` (`5_5`), single memory `basis` (`X` or `Z`) per experiment |
| Observable representation | Raw parity checks `s_x(r), s_z(r) in [0..15]` + `s_x_prev, s_z_prev`, epoch `82-D` non-leaky `obs_82`, and `21-D` posterior `est_theta_z_21` | **Temporal detection events** reshaped `[rounds+1, width]`, `round_widths = [4, 8,..., 8, 4]` (`d=3`) or `[12, 24,..., 24, 12]` (`d=5`) |
| Logical labels & baselines | Simulated `logical_z`, `logical_x`, exact 32-state Bayes floor, static min-weight | Experimental `label`, plus per-shot `pymatching`, `correlated_matching`, and `tensor_network` (partial) |
| Experimental grouping | `96` independent synthetic trajectories (`4,096` rounds each = `393,216` shots) | `130` hardware experiments (`50,000` shots each across fixed `train` / `validation` / `test` splits = `6.5M` shots) |

**Hard Constraint:** Raw `82-D` AVID-DQ vectors (`est_theta_z_21`, `logvar_21`, `hist_16`) are `d=3` single-round code-capacity quantities and cannot be directly equated with Google Sycamore multi-round circuit-level `(R+1) x width` detection matrices.

---

## 2. Exact Google-to-AVID Compatible Feature Mapping

1. **Detection-Event Mapping (`D_8` / `D_4` for `d=3`):**
   - From AVID-DQ `avid_dq_inputs_shots.csv`, restrict to valid consecutive rounds (`valid_x == 1 and valid_z == 1 and round_idx > 0`) and compute consecutive-round detection events:
     $$D_X(r) = s_X(r) \oplus s_X(r-1), \quad D_Z(r) = s_Z(r) \oplus s_Z(r-1)$$
     Unpacked bit vectors yield `8` bulk detection bits (`[DX_0..3, DZ_0..3]`, matching Google `d=3` bulk `width=8`) and `4` basis-specific boundary bits (`DX` for `Z`-error sensing, `DZ` for `X`-error sensing, matching Google `d=3` `t=0` and `t=R` `width=4`).
2. **Dimension-Invariant Multi-Round Summary (`CompatVec-12` across `d=3` and `d=5`):**
   - Group Google shots by `(experiment, round_t)` and AVID-DQ shots into `25`-round trajectory blocks (`t=0..24`), extracting dimensionless normalized detection densities $\bar{d}(t) = \frac{1}{w_t}\sum_{j=0}^{w_t-1} d_{t,j}$, boundary-vs-bulk excess, within-round check entropy, zero/nonzero-syndrome probability, lag-1 temporal autocorrelation, and round-wise linear drift slope.
3. **Adaptive Decoding Space (`AVID-EB-LLR` & Boundary 16-State Posterior):**
   - Google's `syndrome` is reshaped via `np.asarray(syndrome, uint8).reshape(time_steps, width)` masked by `round_widths[t]`.
   - Since `Bauxitiego` does not ship Google's qubit-level `.dem` hypergraph, raw physical qubit-index mapping to AVID's `[[9,1,3]]` `Hx/Hz` C++ binary cannot run directly on multi-round space-time Google data. Instead, we execute:
     - **(a) Online/Epoch Empirical-Bayes Adaptive Detector-Weight Decoder (`AVID-EB-LLR`)**: extracts per-round active-detector probabilities, spatial pair co-activation, temporal lag-1 chain weights, and dynamic calibration-window log-odds shifts (`p_t`) — matching AVID's two-timescale calibration rule — and compares against Google's bundled `pymatching`, `correlated_matching`, and `tensor_network`.
     - **(b) `d=3, r=1` Exact 16-State Boundary Entropy / Oracle Benchmark**: evaluates exact `P(label=1 | 4-bit boundary syndrome)` conditional entropy `H(L|S)` on `d=3, r=1` (`round_widths=[4,4]`) directly against AVID-DQ's 16-state `H(L|S)` ambiguity floor.

---

## 3. Executability Audit Across the Five Requested Tests

| # | Test | Executable Status | Exact Executed Scope & Structural Limitations |
| :-: | :--- | :--- | :--- |
| **1** | **Detection-event distribution equivalence** | **EXECUTABLE** (Direct on `d=3`; Rate/Density Marginals on `d=5`) | Compares mapped `D_X`/`D_Z` 4-bit 16-state distributions and per-detector marginal detection rates (`p_det`, KL, JSD, Wasserstein) between AVID-DQ scenarios and Google `d=3` (`bX`, `bZ`, boundary & bulk, rounds `1..25`), plus rate scaling against `d=5`. Explicit hardware circuit-noise amplitude offset documented. |
| **2** | **Spatial correlation & dependency structure** | **EXECUTABLE** (`8x8` bulk on `d=3`; intra-round normalized correlation summary on `d=5`) | Computes `8x8` Pearson/Phi, Spearman, discrete MI, covariance norm similarity, and experiment/trajectory-level RBF `MMD^2` between AVID-DQ `D_8` and Google `d=3` bulk `width=8` detection bits (plus `d=5` within-round pairwise correlation spectrum). Enforces caveat: correlation != physical XX/XZ/ZZ crosstalk. |
| **3** | **Temporal noise dynamics & non-stationarity** | **EXECUTABLE** (Matched `25`-round blocks) | Compares round-by-round mean detection rate $\bar{d}(t)$ (`t=0..24`), within-shot lag-1..6 ACF, adjacent-round change-point jumps, linear drift slope, and temporal JSD across rounds between Google `r=25` shots and `25`-round AVID-DQ blocks, plus inter-experiment calibration drift across Sycamore chip centers. Explicitly separates intra-shot `25 us` hardware effects from AVID-DQ `256`-round synthetic regimes. |
| **4** | **Logical decoding performance** | **PARTIALLY EXECUTABLE via Compatible Decoder + Bundled Baselines** | Bundled `Bauxitiego` baselines (`pymatching`, `correlated_matching`, `tensor_network`) are evaluated cleanly against ground-truth `label` alongside our AVID-inspired empirical-Bayes adaptive decoder (`AVID-EB-LLR`) and static unweighted syndrome baseline across all `test` split conditions (`d=3` & `d=5`, `bX` & `bZ`) with Wilson & experiment-clustered CIs. Direct execution of raw fixed-pin `[[9,1,3]]` single-round C++/RTL `aa_qec_top` on Google multi-round space-time vectors is **not valid** without Stim `.dem` physical qubit mapping and is explicitly excluded rather than faked. |
| **5** | **Cross-condition generalization** | **EXECUTABLE via `CompatVec-12` & Normalized Posterior Features** | Evaluates: (A) within-Google transfer (`d=3 -> d=5`, `bZ <-> bX`, chip centers `{3_5,5_3} <-> {5_7,7_5}`, short `r<=11` -> long `r>=13`), (B) **AVID-DQ -> Google** dimensionless noise-prior & ambiguity/drift transfer, and (C) **Google -> AVID-DQ** reverse calibration transfer onto `stationary/correlated/burst/drifting` test sets, reporting held-out LER, ECE calibration error, Brier score, and transfer gap. |
