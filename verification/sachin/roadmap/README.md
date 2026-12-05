# Roadmap closure runs (Sachin, 2 Dec 2026)

Independent-challenge work for the AVID integrated plan (20-30 Nov 2026), run on Teraformer09/AVID_EPJ_Patches 3e75ef7 with small analysis-only patches. Simulation only. The daemon is d=3 only. Every number below comes from `results/tables.md`, which `scripts/analyze_roadmap.py` regenerates from the raw data in `data/`.

Order of work: `PREREGISTRATION.md` was committed (447e298) before any of these runs. Deviations are listed at the end.

## What was changed in the daemon (all off by default)
| Option | What it does | Files |
|---|---|---|
| scenario `alias_single_hot_matched` | Z3 replaces pair (4,5); Z3 = 0.081855 so the 16-bin syndrome distribution equals `correlated_noise` exactly (max diff 2.2e-16) | avid_daemon.cpp |
| scenario `heldout_alias_single_08` | Z0 = 0.084806 and Z8 = 0.088742 replace pairs (1,2) and (6,7); same distribution as `heldout_multi_pair_12_67` exactly | avid_daemon.cpp |
| scenario `burst_len` + `--burst-start`, `--burst-rounds` | correlated_noise rates only inside the burst | avid_daemon.cpp |
| `--calibration-labels N`, `--calibration-seed S` | labeled calibration: N simulated labeled shots on a separate RNG; veto the pair rule at syndrome g when the Wilson 95% upper bound of the static fix's failure rate is below 0.5 | avid_daemon.cpp, noise_model.h/.cpp |
| `--scheduler-fifo` | each scheduled bank lands at its own window end + delay (added after the scheduler finding below) | avid_daemon.cpp |
| trace fields | cumulative static and adaptive failures and round count per epoch | avid_daemon.cpp |

No-op checks: with every option off, the patched binary reproduces all 650 earlier calibration runs and a 300-run sample of R1/R3 exactly (failure counts per run).

## Results by plan item
Paired bootstrap 95% CIs over seeds (5000 resamples). LER = logical error rate per round.

**C2 / C7, all nine controller modes (R1, 3150 runs, 50 seeds per scenario).**
- Hot pair: every adaptive mode roughly halves LER. correlated_noise: static 8.93%, joint_dp_proj 4.50% (-49.6% [-50.4, -48.8]), avid_r2d2 4.45% (-50.2%), Bayes-optimal 4.05%. heldout_multi_pair_12_67: static 15.35%, joint_dp_proj -52.6%, avid_r2d2 -53.5%, parameter oracle -62.8%, Bayes-optimal 5.17%.
- Hot single, exactly matched histogram: every adaptive mode makes things much worse on every seed. alias_single_hot_matched: static 3.33%, joint_dp_proj 10.02% (+200.5% [+193.3, +207.9]), avid_r2d2 10.15% (+204.5%), 0/50 seeds better. Held-out heldout_alias_single_08: static 4.34%, joint_dp_proj +248.3%, avid_r2d2 +250.1%. Seeds 3000-3049 drew an easy sample (static 4.1 SE below the exact 4.53%), which inflates these ratios; on seeds 3050-3099 (data/r6.jsonl.gz, data/r6_summary.json) static is 4.49% and joint_dp_proj is +235.3% [+228.2, +242.3], avid_r2d2 +238.0%, with the 256-label effect unchanged (-65.5% and -40.1% vs labels off).
- Policy value (C7): avid_r2d2 is within about one point of joint_dp_proj everywhere; on the hot pair it is -50.2% vs -49.6%; no scenario shows a clear R2D2 advantage over the estimator-only modes. b2_pid and b3_covariance behave like joint_dp_proj.
- Out-of-model noise (C5 within the daemon): readout flips -31.0% (joint_dp_proj), 3-qubit streak -13.4%; avid_r2d2 similar.
- Checks: `heuristic` (same code path as joint_dp_proj) is identical per run; static failure counts are identical across all nine modes for every scenario and seed (matched trajectories). `tuned_static` equals static exactly because its uniform prior gives the same decisions.

**C4 / G3, labeled calibration (R2, 4200 runs). G3 passes the pre-registered rule.**
- heldout_alias_single_08, 256 labels vs labels off: joint_dp_proj -66.6% [-68.3, -64.6], avid_r2d2 -40.8% [-43.0, -38.6] (Holm p = 0.0008 for both).
- heldout_multi_pair_12_67, 256 labels: no harm, it improves: joint_dp_proj -12.6%, avid_r2d2 -10.1%. The hot syndrome is never vetoed there; the observed vetoes are at other syndromes (not isolated as the cause).
- But calibration does not fully remove the harm. Against static on the held-out single: joint_dp_proj with 256 labels is still +16.3% [+11.4, +23.0] (1024 labels: +7.0%), and avid_r2d2 is still +107.2% (about 2x static). The label veto removes the pair rule, but the R2D2 policy's other actions keep hurting.
- Budget: 64 labels veto the hot syndrome in 40-50% of seeds, 128 in 78-88%, 256 or more in 100%.
- Unlabeled calibration (Tirtha's 3e75ef7 mode) makes the single-hot cases slightly worse (+4.6% to +4.8%) and helps the pair cases (-7.7% to -7.8% for joint_dp_proj).
- Cost: 256 labeled shots = 256 rounds = 0.256 ms under the 1 round = 1 us assumption; computing the veto took 12-14 us on average in the daemon (laptop wall clock, not hardware).

**C3, burst length vs commit delay (R3 900 runs + R3F 600 runs).**
- Scheduler finding: the stock causal scheduler (`software/src/control/causal_scheduler.cpp`) keeps one pending slot and each new schedule moves the due round forward. With commit delay longer than the window, no adaptive commit ever lands (weight_bank_commits = 1, the boot commit), so adaptive = static exactly. This happened for every delay of 1500 and 5000 rounds.
- With `--scheduler-fifo` (window 256, 1 round = 1 us): 60 us bursts are never tracked. With a 1.5 ms delay, a 0.6 ms burst is not tracked, a 5 ms burst gets -34.7% (joint_dp_proj), 20 ms -48.4%, 50 ms -51.3%. With a 5 ms delay, a 5 ms burst is not tracked and 20 ms gets -39.0%.

**C6, native Verilator.** Verilator 5.054 (Homebrew) built the repo RTL with `AVID_REQUIRE_NATIVE_VERILATOR=1` (`provenance/rtl_build_provenance.json`: verilator_c++_rtl). The repo testbench passes (K=3: 17 core / 22 AXI cycles, 0 reference mismatches) and the bridge transaction test passes. 890 daemon runs repeated on the native bridge give identical failure counts to the C++ fallback in 890/890 runs.

**G1, leakage.** See `LEAKAGE_AUDIT.md`. No truth reaches ordinary decoding except in the named `b4_oracle` mode. Replay (`--stim-bin`) scores against the static decoder's own output, so replay LERs are not logical error rates.

**R4, exact Bayes-optimal LER** from the true parameters: correlated_noise 4.05%, alias_single_hot 3.20%, alias_single_hot_matched 3.25%, heldout_multi_pair_12_67 5.17%, heldout_alias_single_08 4.53% (static is already optimal there).

## Caveats
- Simulation only, d=3 code capacity in the daemon, no hardware timing. Time figures assume 1 round = 1 us.
- The label rule is Sachin's, not Dhaya's estimator.
- Random-number check: for heldout_alias_single_08 on seeds 3000-3049 the static LER (4.34%) is 4.1 standard errors below the exact value (4.53%). Seeds 2026-2075, 3050-3099, 5000-5049 and a 400,000-round run agree with the exact value (z between -1.3 and +2.1), and the histogram passes a chi-square test. Paired comparisons are unaffected because all modes share the same trajectory per seed.
- `b4_oracle` is a parameter oracle that still applies a pair scale of 1.25, not a Bayes-decision oracle.
- Upstream note: commit 8985ddd (1 Dec) on AVID_EPJ_Patches deleted the merged `verification/sachin/` package from PR #1.

## Deviations from the pre-registration
1. `--scheduler-fifo` and the R3F runs were added after R3 showed that delays longer than the window never commit. R3F is post-hoc and labelled as such.
2. The no-op check covered 650 earlier runs (the plan said 500).
3. Native Verilator rerun used the 650-run calibration matrix plus 240 R2 runs (labels 0 and 256, 10 seeds per scenario and mode).

## Reproduce
From the repository root of this branch, with cmake and (optionally) Verilator:
```
cmake -S software -B software/build_native -DCMAKE_BUILD_TYPE=Release && cmake --build software/build_native --target avid_daemon
cmake -S emulator/bridge -B emulator/bridge/build -DCMAKE_BUILD_TYPE=Release && cmake --build emulator/bridge/build --target avid_cosim_bridge
AVID_REQUIRE_NATIVE_VERILATOR=1 bash emulator/verilator/build.sh        # native RTL bridge (optional)
gunzip -k verification/sachin/roadmap/data/jobs_r1.json.gz
python3 -I verification/sachin/roadmap/scripts/run_matrix.py verification/sachin/roadmap/data/jobs_r1.json r1.jsonl 8 [emulator/verilator/models/avid_cosim_bridge]
cd verification/sachin/roadmap && python3 -I scripts/analyze_roadmap.py data scripts > results/tables.md
```
Same for jobs_r2, jobs_r3, jobs_r3f, jobs_native. The daemon needs a short socket path, so run from the repository root (the runner uses `run/`).

## Added 5 Dec 2026
- `ieee/complete_report.tex` (parts in `ieee/parts/`, PDF `ieee/complete_report.pdf`): complete IEEE report covering Phase 1 (independent analysis and V1), Phase 2 (V2, F10, PR 1, Tasks 23 and 25) and Phase 3 (this closure). Numbers and generated tables come from `ieee/gen_numbers.py`; build with `tectonic complete_report.tex`.
- `reverify/`: re-verification of all three phases (Appendix B of the report): rerun results in `reverify/RESULTS.md`, C++ harness, V1 rerun runner and data, replay packet builder.
- R5 label noise (post-hoc, not pre-registered): `--calibration-label-flip p` flips each calibration label with probability p on a separate RNG stream (p = 0 identical to R2, 800/800). Jobs `data/jobs_r5.json`, raw `data/r5.jsonl.gz`, analysis `scripts/analyze_r5.py data > results/r5_label_noise.md`.
- Corrections: V1 static pair LER 8.87 (not 8.88); exact pair-aware rho statement narrowed; replay table replaced by a three-file rerun with a true-error control. Claim S25 added.
