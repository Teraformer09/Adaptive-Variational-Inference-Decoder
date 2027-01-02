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

---

## 3. AVID V4.1 Full GCS Verification & Matched Modes A–E (`N = 20` Independent Seeds)

- **Execution host:** Google Cloud Shell (`Linux-6.18.66+-x86_64`, Python `3.12.3`, `2` vCPU, `numpy 2.6.0`, `scipy 1.18.1`, `qiskit 2.6.3`, `qiskit-aer 0.18.4`, `pytest 9.2.0`)
- **Source commit evaluated:** `70840d4f380f030a193645260459739b5a8e54aa` (`avid-v4-completion`)
- **Specification ledger (`agent_tools.py check`):** **`AUDIT PASSED: all 207 items present and done`** (`93` core + `114` test, `0` open, `0` blocked)
- **Code profile validation (`scripts/validate_code_profiles.py --all`):**
  - `d=3`: `919034dfd3bad035c9a666160671961311d92fea2ae55f6f19e60bec77a0f3ff` (`ranks=(4,4)`, `[PASS]`)
  - `d=5`: `9ac663655c0975d1ad8c9ac3bf1a4132f4e759625953d5d18b40be9ab793c540` (`ranks=(12,12)`, `[PASS]`)
- **V4 ledger pytest suite (114 test files, JUnit zero-skip check):**
  - Run 1: **`137 passed, 0 failed, 0 errors, 0 skipped`** (`16.19s`)
  - Run 2 (determinism check): **`137 passed, 0 failed, 0 errors, 0 skipped`** (`16.17s`)
- **Pre-existing V2/V3 unit test note:** Running `pytest tests/unit` broadly on GCS also picks up pre-existing C++/Verilator daemon tests (`test_bayes_gap.py`, `test_burst_sweeps.py`, `test_project_pairs_flag.py`, etc.), which reported `4 failed, 42 skipped` solely because Verilator/C++ bridge binaries were not compiled on that VM; none of the 114 V4 ledger tests failed or skipped.
- **10-point mutation check (all restored cleanly):** **`10/10 KILLED`** (`M1` `gf2_in_rowspace`, `M2` `dynamic_circuit_manager`, `M3` `ar1_init`, `M4` `syndrome_recorder`, `M5` `observation_aligner`, `M6` `shadow_bank_manager`, `M7` `experiment_seed_manager`, `M8` `experiment_config_loader`, `M9` `holm_bonferroni`, `M10` `circuit_reconfiguration_manager`).
- **Real defect caught & fixed during verification:** `T110` exposed that `SyndromeRecorder.record()` accepted payloads containing `true_params` and missing required syndrome keys; hardened in `70840d4` to raise `ValueError`.

### Matched Modes A–E Results (`train_seeds=2026..2029`, `eval_seeds=4026..4045`, `60` episodes/distance, `rounds=3`, `shots=64`)

| Distance | Z-LER (`A`/`B`/`C`/`D`/`E`) | X-LER (`A`/`B`/`C`/`D`/`E`) | Est Attr (`B` Syn / `C` Ctrl / `D` Joint) | R2D2 Attr (`B` Syn / `D` Joint) | Paired `D-A`, `D-B` Holm `p` | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| **`d=3`** | `0.1750` (all 5 tied) | `0.0453` (all 5 tied) | `0.667` / `0.333` / `0.517` *(adverse)* | `0.367` / `0.333` *(null)* | `1.0` / `1.0` | `35.42s` |
| **`d=5`** *(software-only)* | `0.2430` (all 5 tied) | `0.0310` (all 5 tied) | `0.667` / `0.333` / `0.350` *(adverse)* | `0.333` / `0.333` *(null)* | `1.0` / `1.0` | `123.87s` |

### Artifact Manifest Verification (`scripts/reproduce_v4_experiments.py --manifest`)

| Artifact | SHA-256 | Status |
|---|---|---|
| `reports/v4/v4_1_matched/summary_d3.json` | `46ca48707984...` | `[MATCH]` |
| `reports/v4/v4_1_matched/trajectories_d3.jsonl` | `1df2fb6180cd...` | `[MATCH]` |
| `reports/v4/v4_1_matched/summary_d5.json` | `7a9e1486e7ee...` | `[MATCH]` |
| `reports/v4/v4_1_matched/trajectories_d5.jsonl` | `8908de1600f4...` | `[MATCH]` |

### Key Scientific Takeaways (Honest Reporting)

1. **Exact Z-LER & X-LER tie across all 5 modes (`A–E`, including offline oracle `E`):** `propose_and_commit_weights` currently emits a *uniform* per-qubit weight vector across all `n_data` qubits, and uniform LLR scaling leaves normalized Min-Sum BP's relative decisions invariant. Per-edge/per-qubit pair-weighted projection is required before any mode can lower LER on these trajectories.
2. **Adverse control-conditioning shift on mechanism attribution:** On both `d=3` and `d=5`, control-only (`C`) and control-informed (`D`) modes collapsed heavily toward `R_P` (false pair attribution rate `1.000` for `C`, `D`, and `D_r2d2`), reducing estimator attribution from `0.667` (`B` syndrome-only) to `0.517` (`d=3`) and `0.350` (`d=5`). R2D2 stayed near chance (`0.333`–`0.367`) under this 4-seed training budget.
3. **Scope boundaries upheld:** No IBM Quantum Runtime calls, no `qiskit.pulse`, FPGA RTL fast path untouched, and `d=5` remains software-only.
