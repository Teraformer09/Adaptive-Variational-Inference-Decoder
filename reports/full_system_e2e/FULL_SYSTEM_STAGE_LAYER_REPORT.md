# AVID End-to-End Full System Report (Default Branch `AVID_EPJ_Patches` @ `7590695`)

- **Default Branch:** `AVID_EPJ_Patches` (`7590695`, PR `#54` merged at `862339a`)
- **Immutable Frozen Baseline:** `avid-v4-sc-bd-frozen-2027-01-02` (`f326616`, untouched)
- **Execution Host:** Google Cloud Shell (`Linux-6.18.66+-x86_64`, `Python 3.12.3`, `GCC 13.3.0`, `Verilator 5.020`, `Qiskit 2.6.3`, `Qiskit Aer 0.18.4`, `QEMU ARM Cortex-A9 + AArch64`, `2` vCPU)
- **GCS Staging Status:** Cleaned (`GCS_ALL_CLEANED`)

## 1. End-to-End Architecture Diagram (Layers 1–5)

- SVG: `visuals/avid_full_pipeline_architecture.svg`
- PNG: `visuals/avid_full_pipeline_architecture.png`

![AVID Full Pipeline Architecture](visuals/avid_full_pipeline_architecture.png)

## 2. Stage-by-Stage Publication Gate Output (`run_publication_gate.sh`, `AVID_EPJ_Patches` @ `7590695`)

| Stage | Description | Result | Key Measured Output |
|---|---|---|---|
| **Stage 0/13** | Clean build & regenerated result caches | `PASS` | Clean workspace confirmed (`--require-clean-git`) |
| **Stage 1/13** | Repo hygiene, architecture (`A01–A09 / Q01–Q21`), provenance, requirements | `PASS` | `31/31` Python (`26.93s`), `7/7` C++ tests, `35/35` contracts/RTL, `4/4` requirements, `d=3` & `d=5` profiles valid |
| **Stage 2/13** | Git commit, V2 checkpoint & frozen config fingerprints | `PASS` | `git_commit=75906959212d...`, `clean=True`, `v2_ckpt=4ac023567ee1...` |
| **Stage 3–4/13** | Native C++ builds (`GCC 13.3.0`) & C++ baseline suite | `PASS` | DMA Ring/Codec, Joint-DP grad `max_err=3.77e-09`, BP `17 cycles = 68 ns @ K=3`, Fast Burst `lag=9 <= 20`, R2D2 V2 82-D, 64-entry commit queue, 32-state Hybrid Fit `max_err=4.90e-10`, `avid_daemon` self-test `183.09 us` |
| **Stage 5/13** | Native **Verilator 5.020** `aa_qec_top` RTL (`--assert`) | `PASS` | `K=1..5 core={7,12,17,22,27} axis={12,17,22,27,32}` (`K=3 → 17 core / 22 AXI cycles`, `ref_mismatches=0`) |
| **Stage 6a/13** | Cross-compiled QEMU guests (`ARM Cortex-A9` & `ARM64 Cortex-A53`) | `PASS` | `arm_cortex_a9 ptr_bits=32 le=1 final_cycle=68`; `aarch64 ptr_bits=64 le=1 final_cycle=68` |
| **Stage 6b/13** | Zero-skip full `simulation/tests/` + `tests/` suite (`avid_stage6b_junit.xml`) | **726/730 `PASS`, `0` skipped** | `1480.93s` (`G3 verdict: PASS 10/10 held-out bursts`). **4 failures** are strictly pre-existing archived CSV/manifest hashes or dry-run (`tests/avid_dq/test_manifest_completeness.py`, `tests/unit/test_calibration_claims_reconciliation.py`, `tests/unit/test_m2_principal_comparison.py` ×2). |
| **Stages 7–13/13** | Scientific campaign (`EXP-01..11`) & `00_..15_` report gate | `STOPPED AT 6b` | Because Stage 6b exited non-zero on those 4 pre-existing manifest/CSV tests under `set -euo pipefail`, Stages 7–13 did not re-execute. Archived outputs from prior green gate remain under `research_tests/results/` (`e6_mid_decode_commit.vcd`, `standalone_rtl_tb.vcd`, `fig_campaign_*.png`, `V2-logs/plots/fig01..fig08*.png`). |

### Additional Full V4 / Layer 1–5 Suite (`junit/v4_all_junit.xml`)
- **`391` tests:** **`385` passed, `3` failed, `0` errors, `3` skipped** (`481.30s`)
- The **3 skipped tests** (`AVID_HELDOUT=1`, `AVID_DIAG=1`, `AVID_STRENGTH=1`) all executed with **0 skips** inside Stage 6b (`tests=730, skipped=0`).
- The **3 failures** are the exact same pre-existing archived CSV hash/dry-run issues (`test_calibration_claims_reconciliation.py`, `test_m2_principal_comparison.py` ×2). **Zero failures in V4.1 / V4.2 / V4.3 / SC-BD / Native-SC-BD / Layer 1–5 functional code.**

## 3. Layer-by-Layer Outputs, Circuits & Pulse SVGs

### Layer 1 — Rotated Surface Codes (`d=3`, `d=5`), Circuits & Pulses
- **Profile hashes:**
  - `d=3` `[[9,1,3]]`: `919034dfd3bad035c9a666160671961311d92fea2ae55f6f19e60bec77a0f3ff` (`n_data=9, n_x=4, n_z=4, X_L=[0,3,6], Z_L=[0,1,2]`)
  - `d=5` `[[25,1,5]]`: `9ac663655c0975d1ad8c9ac3bf1a4132f4e759625953d5d18b40be9ab793c540` (`n_data=25, n_x=12, n_z=12, X_L=[0,5,10,15,20], Z_L=[0,1,2,3,4]`)
- **Circuit Diagrams (SVG + PNG):**
  - `d=3`: `visuals/circuit_d3_rotated_surface.svg` / `visuals/circuit_d3_rotated_surface.png`
  - `d=5`: `visuals/circuit_d5_rotated_surface.svg` / `visuals/circuit_d5_rotated_surface.png`
- **Pulse Waveforms & Layer-1 Overlapping Schedule (SVG + PNG):**
  - `11` scheduled operations (`10` overlapping ops across simultaneous 2Q `CR_CX` and `MEAS_BOX` windows, `1,230 ns` round duration): `visuals/pulse_waveforms_and_schedule.svg` / `visuals/pulse_waveforms_and_schedule.png`
  - *(Note: OpenQASM 2 text export was skipped due to `SurfaceCodeCircuitSpec` keyword signature mismatch `'initial_state'`.)*

![d=3 Rotated Surface Code](visuals/circuit_d3_rotated_surface.png)
![d=5 Rotated Surface Code](visuals/circuit_d5_rotated_surface.png)
![Pulse Waveforms and Schedule](visuals/pulse_waveforms_and_schedule.png)

### Layer 2 — Default Multimodal `R2D2-SC` Policy & Label-Hidden Selector
- Default mode `SC` (`o_syn + o_pulse + o_circuit`), Dueling LSTM Double-Q (`reports/v4_3/d3/r2d2_SC_checkpoint.json`, SHA-256 `b675df3f70a5dba3c96f52e8984599d6d22a769d16ea45e83b454a250081f5fd`).
- Zero-leakage Unix-socket wire protocol enforced: `{"epoch", "rounds", "hist_x", "hist_z"}` only.
- Native 900-run Verilator benchmark archived at `reports/v4_native_sc_bd/NATIVE_SC_BD_REPORT.md`:
  - **Suite A (faithful telemetry):** `correlated_noise` **`-4.245 pp`** vs V3-B (`p=7.82e-03`), `heldout_multi_pair_12_67` **`-7.883 pp`** vs V3-B (`p=7.82e-03`), `alias_single_hot_matched` **`-5.913 pp`** vs V3-D (`p=7.32e-04`), `heldout_alias_single_08` **`-9.627 pp`** vs V3-D (`p=7.13e-03`).
  - **Suite B (adversarial / uncorrelated telemetry):** Exposes shortcut reliance on control telemetry (`gen3` `+3.979 pp` vs D, `gen4` `+6.222 pp` vs B, `gen5` `94.6% D`), honestly flagged for retraining on randomized/adversarial mixtures.

### Layer 3 — Slow-Loop C++ Estimator (`avid_daemon`) & Unmodified Mode B / Mode D
- `noise_model.{h,cpp}` **0 bytes modified**.
- Exact 16-state Joint-DP L-BFGS gradient error **`3.77e-09`**; 32-state Hybrid Calibration Fit error **`4.90e-10`**.
- Bit-exact native parity verified: `V3-B == V4-B` and `V3-D == V4-D` across all scenarios.

### Layer 4 — HAL / Co-Sim Bridge, Commit Queue & QEMU Emulation
- Causal 64-entry commit queue passes `D > W` non-starving & newest-due arbitration.
- QEMU ARM Cortex-A9 (`32-bit`) & ARM64 Cortex-A53 (`64-bit`) cross-compiled ELFs both pass self-test (`final_cycle=68`).

### Layer 5 — Verilator 5.020 FPGA RTL Decoder (`aa_qec_top.sv`)
- `K=1..5 core={7,12,17,22,27}`, `axis={12,17,22,27,32}`, **`K=3 → 17 core (68 ns @ 250 MHz) / 22 AXI cycles`, `ref_mismatches=0`**.
- Archived RTL VCD waveforms in repo: `research_tests/results/waveforms/e6_mid_decode_commit.vcd`, `research_tests/results/waveforms/standalone_rtl_tb.vcd`.

## 4. Known Follow-Up Items
1. Re-normalize / refresh the 4 pre-existing archived CSV/manifest hashes (`test_manifest_completeness.py`, `test_calibration_claims_reconciliation.py`, `test_m2_principal_comparison.py`) so Stage 6b exits `0` and unlocks fresh Stages 7–13 execution.
2. Retrain `R2D2-SC` on randomized/adversarial control telemetry (`gen3–gen5`) plus label-calibrated confidence checks so it cannot rely on pulse shortcuts.
3. Update `SurfaceCodeCircuitSpec` call in `scripts/generate_full_system_visual_bundle.py` to also export `surface_code_d{3,5}_r2.qasm`.
