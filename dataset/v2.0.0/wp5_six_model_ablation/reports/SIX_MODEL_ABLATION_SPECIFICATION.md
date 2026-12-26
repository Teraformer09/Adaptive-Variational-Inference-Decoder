# WP5 Frozen Six-Model Ablation Specification

- **Schema:** `avid-dq-wp5-v1.0.0` | **Seed:** `20261218` | **Execution:** `gcs_cloud_shell`
- **Shortlist (4 Supervised + 2 RL):** MLP (`mlp`), LSTM (`lstm`), AlphaQubit-Inspired Spatiotemporal Transformer (`st_transformer`), Surface-Code Topology GNN (`gnn`), Dueling Double DQN (`dqn`), and R2D2 (`r2d2`).
- **Non-Neural Baselines:** `google_pymatching`, `google_correlated_matching`, `google_tensor_network` (coverage-audited), `avid_eb_llr_compatible`, `static_majority_prior`, and `avid_dq_static_lut_z`.
- **Track A Split Contract:** Experiment-disjoint 2-Fold Center-Grouped Split (`Fold 0: train=3_5, val=5_3, test={5_7, 7_5}`; `Fold 1: train=5_7, val=7_5, test={3_5, 5_3}`) across `test.parquet` (`52,000` held-out OOF `d=3` shots: `26,000` X + `26,000` Z across all `104` experiments), zero experiment overlap between train, val, and test.
- **Track B Split Contract:** Strictly trajectory-disjoint AVID-DQ splits (`48 train / 16 val / 32 test = 131,072` held-out shots across `stationary`, `correlated`, `burst`, `drifting`), evaluating both causal supervised decoding (`B1`) and closed-loop Q7.8 adaptive control (`B2`, including `r2d2_v2_frozen_82d`).
- **RL Anti-Leakage Separation:** DQN and R2D2 NEVER train on static Google test labels; Track A calibrates interactive environments strictly on fold-`train` centers and evaluates RL policies separately from supervised classifiers.
