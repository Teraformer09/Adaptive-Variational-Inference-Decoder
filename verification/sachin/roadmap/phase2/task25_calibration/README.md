# Calibration on vs off, daemon at upstream 3e75ef7 (run here, 2 Dec 2026)

What was run: avid_daemon built from Teraformer09/AVID_EPJ_Patches 3e75ef7 (cmake, software/), plus the V2 alias_single_hot scenario patch (v2_daemon/v2_daemon_alias_single_hot.diff, applies cleanly). Bridge: the repo's C++ cycle-exact fallback (emulator/bridge, no Verilator on this Mac), so these are NOT Verilator RTL results. Simulation only.
Configs per seed: static; joint_dp_proj calibration off/on (256 shots); avid_r2d2 calibration off/on (256 shots). The daemon loaded the V2 82-D checkpoint (checkpoints/v2/r2d2_v2_trained.bin, used_v2_controller true). 4096 rounds, window 256.
Seeds: scenarios correlated_noise, alias_single_hot, heldout_multi_pair_12_67 on 2026-2035 (10 each); heldout_multi_pair_12_67 also on 3000-3099 (100). 500 runs, 0 failures.
CIs: paired bootstrap over seeds (5000 resamples) on the relative change in mean LER.

Files: run_cal_batch.py (runner, cwd = the 3e75ef7 worktree), analyze.py, cal_test_seeds.json, cal_heldout_3000.json, results_table.txt.

Sanity check: calibration-off numbers match the earlier V2 b49d0ea runs (alias_single_hot static 3.28, joint_dp_proj 9.27; correlated_noise 8.87 and 4.58).

Limits: the daemon calibration draws its shots from the evaluated scenario's own true parameters at round 0, so "on" gets a prior from the right regime; I did not test calibration on a mismatched regime. Seeds only change RNG draws, not the regime, so heldout_multi_pair_12_67 on 3000-3099 is held-out by regime name, not by data. The calibration here is syndrome-only (no labels). I did not test why the gain appears (likely the first 256-round window, not checked).
