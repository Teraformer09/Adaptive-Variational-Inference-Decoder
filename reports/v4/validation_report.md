# AVID V4 Validation Report (First-Pass Smoke Suite)

## 1. Automated Verification

- **V4 target test suite (`13` files, `14` tests):** `14 passed in 10.71s` (zero skips)
- **Code profile CLI (`scripts/validate_code_profiles.py`):** `d=3` (`919034dfd3bad035...`, ranks `4,4`) and `d=5` (`9ac663655c0975d1...`, ranks `12,12`) `[PASS]`
- **Pulse trace CLI (`scripts/inspect_control_traces.py`):** `105` scheduled ops, `25.54 us` total duration, separate commanded/delivered ratios (`0.9928`–`1.0182`)
- **Double-counting guard:** Coherent Hamiltonian-owned edges reject duplicate independent stochastic injection.
- **Qiskit Pulse / IBM Runtime:** Zero `qiskit.pulse` imports; zero Runtime calls.

## 2. First-Pass Matched Ablation Results (Honest Reporting incl. Null & Adverse Outcomes)

| Distance | Est (Syn / Ctrl) | Q-Learning (Syn / Ctrl) | R2D2 Graph (Syn / Ctrl) | Z-LER (Static / Syn / Ctrl) | Report SHA-256 |
|---|---:|---:|---:|---:|---|
| **`d=3`** (`N_eval_seeds=3`, `9` eps) | `0.667` / `0.667` | `1.000` / `0.333` *(adverse)* | `0.333` / `0.333` *(null)* | `0.1632` / `0.1632` / `0.1632` | `f117146ab007...` |
| **`d=5`** (`N_eval_seeds=3`, `9` eps, software-only) | `0.667` / `0.333` *(adverse)* | `0.000` / `0.000` *(null)* | `0.333` / `0.333` *(null)* | `0.2222` / `0.2222` / `0.2222` | `c10f1265ce41...` |

### Scientific Interpretation & Next Scaling Step

1. **Why control-informed variants showed null/adverse smoke scores:** With only `2` training seeds (`6` episodes) and random Gaussian `delivered/commanded` ratio jitter, the coarse tabular/prior-shift conditioning overfit to spurious amplitude fluctuations (directly demonstrating the V4 roadmap's Risk #2/#3: *"Command differs from delivered signal"* and *"Overfitting to pulse overlap"*).
2. **Why `Z-LER` matched across static/adaptive:** Under `R_S`/`R_P`/`R_B`, uniform single-qubit LLR scaling leaves the relative Min-Sum BP ordering unchanged; resolving `Z_3` vs `Z_4 Z_5` aliasing requires per-edge pair-weight projection and a larger multi-seed discriminative campaign (`N >= 20` independent seeds) where control traces genuinely separate overlapping-gate vs non-overlapping-gate regimes.
3. **Boundaries intact:** Existing FPGA fast-path RTL is unchanged; `d=5` remains software-only; no IBM Quantum hardware claims are made.
