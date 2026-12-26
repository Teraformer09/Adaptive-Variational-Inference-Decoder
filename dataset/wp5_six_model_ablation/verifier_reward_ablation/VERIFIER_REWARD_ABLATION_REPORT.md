# Five-Stage Verifier-Driven Sparse Reward — WP5 Track B2 Ablation Scoreboard

- **Dataset:** `avid-dq-v1.0.0` (`48` train / `32` strictly disjoint held-out test trajectories = `131,072` QEC rounds)
- **RL Protocol:** Pure-NumPy `R2D2Network` (82-D LSTM, 6 actions, `γ=0.96`), **zero oracle supervision** (`action_margin_weight=0.0`, `gain_loss_weight=0.0`), `96` shared behavioral train episodes, `160` TD updates/arm, `3` training seeds `[2026, 2027, 2028]`, Stage A normalizer + ridge potential fitted **strictly on train** and frozen before Stage B.
- **Runtime:** `1055.2s` | **Boundary:** Simulation only (code-capacity `d=3` Q7.8 BP + OSD-0).

| Policy | Kind | Z LER (mean ± std) | Rel vs Static | Stat | Corr | Burst | Drift | Ep Rew | Switch | `p` vs Static | `p` vs Arm 0 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_prior_k3` | Baseline | 8.747% ± 0.000% | +0.00% | 2.640% | 10.306% | 11.209% | 10.834% | 6.39 | 0.000 | 1 | — |
| `avid_eb_heuristic` | Baseline | 8.663% ± 0.000% | +0.96% | 3.638% | 10.083% | 10.645% | 10.287% | -5.47 | 0.000 | 0.4989 | — |
| `r2d2_v2_frozen_82d` | Baseline | 8.660% ± 0.000% | +0.99% | 2.640% | 10.226% | 11.014% | 10.760% | 5.31 | 0.117 | 0.001467 | — |
| `arm0_dense_only` | Pure-RL (ls=0.0, lp=0.0) | 8.607% ± 0.061% | +1.60% | 2.701% | 10.256% | 10.898% | 10.573% | 2.34 | 0.353 | 0.009538 | 1 |
| `arm1_dense_plus_event` | Pure-RL (ls=0.25, lp=0.0) | 8.625% ± 0.040% | +1.40% | 2.659% | 10.276% | 10.923% | 10.639% | 2.59 | 0.325 | 0.01498 | 0.6005 |
| `arm2_dense_plus_pbrs_2blk` | Pure-RL (ls=0.0, lp=0.4) | 8.669% ± 0.101% | +0.90% | 2.984% | 10.269% | 10.854% | 10.567% | 1.94 | 0.269 | 0.2206 | 0.08198 |
| `arm3_full_5stage_2blk` | Pure-RL (ls=0.25, lp=0.4) | 8.591% ± 0.044% | +1.78% | 2.754% | 10.248% | 10.822% | 10.542% | 2.44 | 0.252 | 0.0194 | 0.86 |
| `arm4_full_5stage_1blk` | Pure-RL (ls=0.25, lp=0.4) | 8.595% ± 0.062% | +1.74% | 2.738% | 10.285% | 10.802% | 10.552% | 2.52 | 0.293 | 0.03688 | 0.8797 |
