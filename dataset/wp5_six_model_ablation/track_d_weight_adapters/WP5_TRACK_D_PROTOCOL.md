# WP5 Track D — Same-Job Weight-Adaptation Ablation Protocol

## 1. Why Track D Fixes the Track A/B/C Apples-to-Oranges Gap

In WP5 Tracks A, B1, and C, supervised models (`MLP`, `LSTM`, `ST-Transformer`, `GNN`) predicted the **logical flip bit directly** (replacing the decoder), while AVID's controllers (`R2D2`, `joint_dp_proj`, `avid_eb_heuristic`) **adapted Q7.8 decoder weights** for `Q7.8 Min-Sum BP + OSD-0`.

**Track D puts every architecture on the exact same job:**

```text
Causal Syndrome Window History (s_x histogram, zero test-time labels, zero truth LER)
        │
        ▼
  [Weight Adapter: MLP | LSTM | Transformer | GNN | R2D2+5-Stage | Layer 3 MAP]
        │  outputs continuous Q7.8 LLR vector (9 qubit weights, in [16, 1536])
        ▼
  Fixed Fast Decoder: [[9,1,3]] Q7.8 Min-Sum BP + OSD-0 (identical across ALL models)
```

## 2. Shared Multi-Regime Training Split (Zero Test Leakage)

All five learned weight adapters (`adapter_mlp`, `adapter_lstm`, `adapter_transformer`, `adapter_gnn`, `adapter_r2d2_5stage`) train strictly on the **same multi-regime synthetic training distribution**:
- `stationary` uniform noise (`p_z = 0.008`, `p_zz = 0.002`)
- Random **in-distribution** crosstalk pairs from `{0, 2, 3, 5, 6, 7, 8, 9, 10, 11}` (holding out pairs `1=(1,2)` and `4=(6,7)` **strictly unseen**!)
- Random **in-distribution** single-qubit hotspots from `{0, 1, 2, 4, 5, 6, 7, 8}` (holding out `Z_3` hotspot / `alias_flip` **strictly unseen**!)
- Time-varying bursts & slow drift trajectories

Target for the 4 supervised weight adapters (`MLP`, `LSTM`, `Transformer`, `GNN`): **source-train `project_q78_weights_d3(theta_true)`** (exact target Q7.8 LLRs on training windows only).
Target for `adapter_r2d2_5stage`: **pure-RL TD loss** with the **5-stage verifier-driven sparse reward** (zero oracle action-margin or gain-supervision leakage).

## 3. Five Test Regimes (`12` Disjoint Seeds `51000..51011` × `16` Epochs × `256` Rounds = `49,152` Rounds/Regime; `245,760` Total)

1. **`in_dist_stationary`**: Uniform low background (`p_z=0.008, p_zz=0.002`) — tests no-harm stability.
2. **`unseen_pairs_12_67`**: Held-out multi-pair crosstalk `(1,2)` + `(6,7)` — tests zero-shot spatial generalization.
3. **`migrating_pair`**: Active pair switches every 4 epochs `(4,5) → (3,4) → (1,2) → (6,7)` — tests continuous drift tracking.
4. **`abrupt_burst_12_67`**: Ep `0–3` stationary → Ep `4–11` unseen `(1,2)+(6,7)` burst → Ep `12–15` recovery — tests burst speed & clean recovery.
5. **`alias_flip_z3`**: Matched syndrome histogram where `Z_3` replaces `(4,5)` — tests alias confusion (`0` labels vs explicitly separated `N=256` `hybrid_ab`).

## 4. Metrics & Statistical Tests

- **Primary:** Overall Z-LER (%) per regime + 4-regime non-alias mean + 5-regime mean, scored on the **exact same per-round `(s_x, err_z)` test streams**.
- **Secondary:** **Q7.8 Weight RMSE vs `oracle_true_theta_q78`** (directly measures weight-adaptation accuracy independent of decoding noise!), regret over `oracle_true_theta_q78` (pp), and seed-paired **5,000× bootstrap 95% CIs + Wilcoxon `p`-values**.
- **Boundary:** Simulation only (`d=3` code-capacity noise, pure-NumPy implementations, no physical FPGA/QPU claims).
