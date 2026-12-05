# Re-verification of the complete report (5 Dec 2026)

What was rerun and the outcome is in Appendix B of `ieee/complete_report.tex`. This folder holds the pieces that were not already in the repository.

| File | Purpose |
|---|---|
| `harness.cpp` | C++ harness over the unchanged V1 `noise_model.cpp`, `lbfgs_optimizer.cpp`, `lbfgs_solver.cpp` (54da68d). `V t0..t20` prints marginal and pair-projected Q7.8 LLRs; `H h0..h15` fits a histogram with 20/22/300 L-BFGS iterations. |
| `check.py` | 3,000 random vectors (C++ vs Python port) and 160 Stim windows (Table XII). |
| `v1run.py` | V1 daemon batch runner (short socket paths for macOS). |
| `v1_full.json.gz`, `v1_drift.json.gz`, `v1_burst.json.gz` | V1 reruns: 100-run matrix, drift, burst windows. |
| `replay_gen.cpp` | Builds replay packet files with the repository codec `avid_pack_packet_u64`: A sequence numbers, B zeros, C true errors. |

## Commands
```
# V1 build (scratch worktree)
git worktree add --detach /tmp/v1 54da68d && cd /tmp/v1 && git apply <handoff>/daemon/daemon_scenario_patch.diff
cmake -S software -B build/sw -DCMAKE_BUILD_TYPE=Release && cmake --build build/sw --target avid_daemon
cmake -S emulator/bridge -B build/br -DCMAKE_BUILD_TYPE=Release && cmake --build build/br

# C++ checks
cd /tmp/v1/software && c++ -O2 -std=c++17 -Isrc -Iinclude -I.. <this>/harness.cpp src/inference/noise_model.cpp src/inference/lbfgs_optimizer.cpp src/estimator/lbfgs_solver.cpp -o /tmp/harness
python check.py <handoff>/analysis_scripts /tmp/harness          # needs stim, pymatching, numpy, scipy

# V1 daemon reruns
export V1_BRIDGE=/tmp/v1/build/br/avid_cosim_bridge V1_DAEMON=/tmp/v1/build/sw/avid_daemon V1_CHECKPOINT=/tmp/v1/checkpoints/r2d2_v1_trained.bin
python v1run.py correlated_noise,alias_single_hot static,marginal_lbfgs,joint_dp_proj,avid_r2d2,b4_oracle 2026,...,2035 4096 256 v1_full.json
python v1run.py slowly_drifting_noise static,joint_dp_proj,avid_r2d2,b4_oracle 2026,...,2035 4096 256 v1_drift.json
python v1run.py burst_disturbance,short_burst_60us_vs_10ms static,joint_dp_proj,avid_r2d2 2026,...,2035 4096 256,1024 v1_burst.json

# Replay files: errors sampled from correlated_noise (q4 .055, pair45 .075), numpy seed 2026, one integer per line (replay_errz.txt); results in replay_results.json
c++ -O2 -std=c++17 -I/tmp/v1/software/src replay_gen.cpp /tmp/v1/software/src/ingress/packet_validator.cpp -o gen && ./gen < errz.txt
avid_daemon --backend sim --socket S --scenario correlated_noise --controller-mode static --rounds 4096 --window 256 --seed 2026 --stim-bin A_seq.bin --metrics-out a.json
```
Results: A 3,970 failures, B 0, C 361 (equal to the independent count).

Phase 1 scripts were rerun from `handoff2/analysis_scripts` in a fresh venv (Stim 1.16, PyMatching 2.4); Phase 2 and 3 from stored raw data (`task25_calibration/analyze.py`, `scripts/analyze_roadmap.py`, `scripts/cmp_native.py`).
