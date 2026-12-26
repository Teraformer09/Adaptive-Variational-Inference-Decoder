# WP5 Track C — Out-of-Distribution (OOD) Distribution-Shift & Zero-Retrain Adaptation Protocol

## 1. Why This Benchmark Matters (Significance Over Track B1)

On **WP5 Track B1** (`avid-dq-v1.0.0`, `131,072` held-out test shots), all four supervised neural decoders (`mlp`, `lstm`, `st_transformer`, `gnn`) tied at **`6.966%` Z-LER**:

| Split / Scenario | Exact Empirical Bayes Floor (`s_x → logical_z`) | WP5 Track B1 Supervised Models |
| :--- | ---: | ---: |
| **Pooled test (`n = 131,072`)** | **`6.966%`** | **`6.966%`** |
| `stationary` (`n = 32,768`) | `4.620%` | `4.620%` |
| `correlated` (`n = 32,768`) | `10.104%` | `10.104%` |
| `burst` (`n = 32,768`) | `6.012%` | `6.012%` |
| `drifting` (`n = 32,768`) | `7.129%` | `7.129%` |

**Scientific implication:** On fixed, in-distribution, single-round `s_x → logical_z` classification, **`6.966%` is the information-theoretic Bayes floor**. No algorithm—adaptive or static, RL or supervised—can beat it when test rounds follow the labeled training distribution. Moreover, Track B1's noise stream (`stationary` floor `4.620%`) and Track B2's closed-loop stream (`static_prior_k3` `2.640%`) used different noise-sampling parameters, so their LER columns must **never** be ranked side by side.

**Track C resolves both issues directly** by testing the exact hypothesis an adaptive two-timescale decoder is built to satisfy:

> **Hypothesis (H_OOD):** *When the physical noise distribution shifts at test time with **zero retraining labels**, online adaptive AVID controllers (`R2D2 + 5-stage verifier reward`, `joint_dp_proj`, `r2d2_v2_frozen_82d`) achieve lower logical error rate and lower regret above the exact test-distribution Bayes floor than frozen supervised decoders (`MLP`, `GNN`, `LSTM`, `ST-Transformer`, and the exact source-domain Bayes lookup table).*

---

## 2. Controlled Experimental Design (Apples-to-Apples Shared Stream)

- **Code & Decoder:** Rotated `[[9,1,3]]` CSS surface code (`d=3`), Z-error channel, X-syndrome `s_x ∈ {0..15}`.
- **Shared Per-Round Stream:** Every model—frozen supervised, static LUT, online adaptive AVID, calibrated `hybrid_ab`, and the exact oracle Bayes ceiling—is scored on the **exact same `(s_x, err_z)` rounds** per seed.
- **Sample Size:** `n = 20` independent test seeds (`41000..41019`, strictly disjoint from all training seeds) × `16` epochs × `256` rounds/epoch = **`81,920` rounds per shift** (**`327,680` total test rounds** across 4 shifts).
- **Source Training Split (for frozen supervised models & pure-RL policies):** `48` source-domain trajectories × `16` epochs × `256` rounds = **`196,608` rounds** per source regime, disjoint from test seeds.

### Four Controlled OOD Shift Scenarios

| Shift ID | Source Train Distribution | Unseen Test Distribution (`20` disjoint seeds) | Scientific Question |
| :--- | :--- | :--- | :--- |
| **`Shift 1: unseen_pairs`** | `correlated_noise` (hot pair `(4,5)`, `Z_4`) | `heldout_multi_pair_12_67` (unseen pairs `(1,2)` & `(6,7)`) | Can online adaptation discover new spatial correlations without retraining labels? |
| **`Shift 2: alias_flip`** | `correlated_noise` (`s_x=0x04` favors `Z_4 Z_5`) | `alias_single_hot_matched` (matched histogram; `Z_3` replaces `(4,5)`) | Exposes uncalibrated alias ambiguity vs `N=256` one-shot `hybrid_ab` calibration |
| **`Shift 3: abrupt_burst`** | `stationary` (uniform low noise) | Ep `0–3` stationary → Ep `4–11` unseen `(1,2)+(6,7)` burst → Ep `12–15` stationary | Can the controller adapt fast to sudden bursts and recover cleanly? |
| **`Shift 4: migrating_pair`** | `correlated_noise` (fixed pair `(4,5)`) | Pair migrates every 4 epochs: `(4,5) → (3,4) → (1,2) → (6,7)` | Can online adaptation continuously track non-stationary spatial drift? |

---

## 3. Models Compared & Label-Budget Transparency

> **Pure-NumPy disclosure:** Because `torch` is not installed in the local execution environment, the four supervised architectures are implemented faithfully in pure NumPy. To eliminate any concern about architecture capacity, **`sup_source_bayes_lut`** (the exact source-domain Bayes-optimal `s_x → l_z` lookup table) is included—**no frozen single-round `s_x` model of any library or size can beat it on the source domain**.

| Category | Model ID | Test-Time Labels | Notes |
| :--- | :--- | ---: | :--- |
| Reference ceiling | `oracle_test_bayes_floor` | Oracle (non-deployable) | Exact `min(P(s,0), P(s,1))` under true test `theta_z` per epoch |
| Static baseline | `static_lut_z` | `0` | Hardware default `STATIC_LUT_Z` |
| Frozen supervised | `sup_source_bayes_lut` | `0` *(196,608 source train)* | Exact ceiling of any frozen single-round `s_x` classifier |
| Frozen supervised | `sup_mlp_numpy` | `0` *(196,608 source train)* | 2-layer GELU MLP on `[s_x_bits, s_x_prev_bits]` |
| Frozen supervised | `sup_gnn_numpy` | `0` *(196,608 source train)* | `[[9,1,3]]` check–qubit bipartite message-passing GNN |
| Frozen supervised | `sup_lstm_numpy` | `0` *(196,608 source train)* | 4-round temporal sequence LSTM |
| Frozen supervised | `sup_attn_numpy` | `0` *(196,608 source train)* | 4-round self-attention/transformer encoder |
| Online adaptive | `avid_eb_heuristic` | `0` | Online 16-bin MAP fit + fixed heuristic |
| Online adaptive | `joint_dp_proj` | `0` | Online 16-bin MAP fit + pair projection |
| Online adaptive | `r2d2_v2_frozen_82d` | `0` | Frozen V2 checkpoint (`checkpoints/v2/r2d2_v2_trained.bin`) |
| Online adaptive | `r2d2_arm0_dense` | `0` | Pure-RL R2D2 trained on `R_dense` only (`3` seeds) |
| Online adaptive | `r2d2_arm3_5stage` | `0` | Pure-RL R2D2 trained on **5-stage verifier sparse reward** (`3` seeds) |
| One-shot calibrated | `joint_dp_proj+hybrid_ab256` | **`256`** *(labeled cal split)* | `fit_rule_a` + Wilson 95% veto; explicitly separated from `0`-label arms |
| One-shot calibrated | `r2d2_arm3+hybrid_ab256` | **`256`** *(labeled cal split)* | `fit_rule_a` + Wilson 95% veto + `arm3` controller; `3` seeds |

---

## 4. Statistical Protocol & Anti-Rigging Rules

- **Primary metric:** Overall Z-LER (%) on the exact shared stream (`81,920` rounds/shift).
- **Secondary metrics:** Regret over `oracle_test_bayes_floor` (`pp`), per-phase LER on `Shift 3` (prefix / burst / recovery), switch rate, and test-time label count.
- **Hypothesis testing:** Seed-paired (`n = 20`), **5,000× paired bootstrap 95% percentile CIs** and paired **Wilcoxon signed-rank `p`-values** comparing `r2d2_arm3_5stage` vs each frozen supervised model and vs `r2d2_arm0_dense`.
- **Anti-rigging rule:** Every shift is reported in full—including **`Shift 2` (`alias_flip`)**, where *all* unlabeled models (both frozen supervised and unlabeled adaptive) suffer from exact histogram ambiguity and only the explicitly labeled `N=256` `hybrid_ab` arms recover.
- **Boundary:** Simulation only (`d=3` code-capacity noise, no physical FPGA or cryogenic QPU hardware claims).
