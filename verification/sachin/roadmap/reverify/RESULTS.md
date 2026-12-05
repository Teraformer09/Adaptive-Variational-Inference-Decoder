# Re-verification results (5 Dec 2026; macOS, Stim 1.16, PyMatching 2.4)

Number trace: 545 distinct numbers in the report traced to source files before the label-noise section was added.

| Check | Result |
|---|---|
| check_ambiguity_table.py | DP vs brute force 9.25e-14; Dhaya table exact; 93.2% at 0x4 |
| check_stim.py | chi2 p = 0.275, 0.093, 0.785, 0.427 (range 0.09-0.79) |
| check_decoders.py | gradient 6.44e-10; rank 9; PyMatching 0/4800; Z4Z5 0.023, Z3 0.030 |
| run_b.py (Table IV) | max per-cell mean diff 0.0075 points; all entries identical at 2 decimals |
| run_trap.py | trap curve max diff 3.4e-6; x=1: static 3.27, projection 10.34 (+216%) |
| run_a1/a2, run_sweep, run_xz, run_d5, run_d5_variants, d5_structure, d5_rank | identical to stored CSVs (rho cells, break-even, rank 9/13/41) |
| run_c.py | within sampling noise; max move 2.04 points (naive estimator, alias swap, q=0.02) |
| run_fix.py | worst case 256 labels 0.78 (stored 0.79), 1024 labels 0.25 (0.22) |
| run_fix_circuit.py | single case at 1024 labels 12.75 (q=0.01), 13.34 (q=0.02); stored 12.78, 13.37 |
| C++ harness, 3000 vectors | 0 differ, max 0; projection changes LLRs in 2,594 |
| C++ harness, 160 windows | 2.54 / 4.10 / 9.71 / 4.21 for py, 20, 22, 300 it.; 160/160 tables identical |
| V1 daemon 100-run matrix | 100/100 bit-identical; static pair LER 8.8747% (reported 8.87) |
| V1 drift (40 runs) | 2,664 / 1,722 / 1,719 / 1,599 failures |
| V1 burst (120 runs) | 4.82/4.64, 6.63/4.68, 5.01/4.61, 5.84/4.61; model 4.91/8.84, 6.86/9.60, 5.72/9.60, 6.02/8.64 |
| Replay (replay_results.json) | 4096 packets, 936 non-trivial; A 3,970, B 0, C 361 (independent count 361) |
| Task 25 analyze.py | identical to results_table.txt |
| V2 v2_runs.json | -48.4% [-49.7,-47.1], +182.4% [+164.7,+202.1]; static identical 20/20 |
| F10 | 23/24 and 21/24 seeds better |
| Phase 3 analyze_roadmap.py, gen_numbers.py, cmp_native.py | identical; 890/890 |

## Derived values quoted in the report (6 Dec 2026 trace)
| Value | Derivation |
|---|---|
| 0.0819, 0.0848, 0.0887 | exact matched single rates from `alias_match_rate()` in avid_daemon.cpp: 0.081855 (Z3), 0.084806 (Z0), 0.088742 (Z8) |
| 4e-5, about 1 in 24,000 | two-sided normal tail at 4.1 SE: erfc(4.1/sqrt 2) = 4.13e-5 = 1/24,204 |
| 450 runs | data/jobs_r6.json: 50 seeds (3050-3099) x (3 R1 modes + 2 modes x 3 label settings); calibration seeds 4050-4099 |
| 950 runs | no-op reproduction: 650 earlier calibration runs + 300 scheduler checks (README) |
| 5001 | bootstrap p floor with 5000 resamples: 1/(5000+1), before Holm x4 |
| 260 | calibration records in the repository on/off runs: 60 (test seeds) + 200 (held-out seeds) |
| 553 -> 562 | distinct numbers in the report before and after the review fixes; all traced to a source file or to this table, apart from notation (seed ranges, sets, the flip list), a diagram spacing and a bibliography page range |
