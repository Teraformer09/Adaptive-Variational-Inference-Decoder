# AVID V4 Implementation Status

- **Branch:** `avid-v4-control-informed` (branched from `layer1-noise-stimulus` @ `b663c25`; frozen `AVID_EPJ_Patches` @ `1fc253a` untouched)
- **Scope:** Simulation only — no IBM Quantum Runtime calls, no `qiskit.pulse`, no FPGA fast-path RTL redesign, and no `d=5` RTL capability claim.

| Component | Status | Notes |
|---|---|---|
| `architecture/code_model/` | Implemented & tested | Canonical JSONs (`rotated_surface_d3.json`, `rotated_surface_d5.json`), `code_schema.json`, single-source `code_validator.py` wrapper |
| `architecture/contracts/` | Implemented | `circuit_config_v1.yaml`, `pulse_trace_v1.yaml`, `noise_channel_v2.yaml`, `syndrome_packet_v2.yaml`, `control_observation_v1.yaml` |
| `simulation/reference/quantum_state/` | Implemented & tested | `logical_state_preparation.py`, `state_validation.py` |
| `simulation/stimulus/hardware/circuits/` | Implemented & tested | Added `dynamic_circuit_manager.py` (rejects mid-round mutation) |
| `simulation/stimulus/hardware/pulse/` | Implemented & tested | Time-varying `J/K/L(t)` midpoint Hamiltonian executor + separate commanded/delivered trace builder |
| `simulation/stimulus/hardware/noise/` | Implemented & tested | AR(1)/OU processes, sparse `ZZ`/`XX`/`XZ`, spectator neighbors, burst regimes, double-counting guard |
| `simulation/stimulus/telemetry/` | Implemented & tested | Control trace recorder, syndrome recorder, clock synchronizer, isolated hidden ground-truth recorder |
| `simulation/runtime/` & `avid/layer1/` | Implemented & tested | Orchestrator, seed manager, config loader, packet v1/v2 wrappers |
| `avid/layer2/` | Implemented & tested | Alignment/fallback, typed graph normalizer, control-conditioned MAP/L-BFGS, R2D2 graph agent, Q-learning baseline, atomic shadow bank |
| `decoder/` | Implemented & tested | Software normalized Min-Sum BP (`alpha=0.75`) + X/Z fusion (`d=3` & `d=5`) |
| `experiments/` & `scripts/` | Implemented & executed | `d=3` and `d=5` smoke ablations archived under `reports/v4/` |
