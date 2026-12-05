Independent F10 run (Sachin). Simulation only, full L1->L3->C++17 L2->Verilator RTL (layer5 aa_qec_top.sv built locally, Verilator 5.020).
Source: chasinrukup layer5 research_tests/suites/group_e_f_system_and_rtl.py, F10 section extracted unchanged except seed base and N (f10_runner.py). Checkpoint layer2 v2/r2d2_v2_trained.bin.
Commands: AVID_LAYERS_ROOT=/home/claude/v2ws python3 f10_runner.py <base_seed> 24 out
- base 2030 (official seeds, reproduction): AVID -17.19% vs static, CI [-20.99,-13.21], 23/24 seeds better, Holm p 1.0e-7
- base 2060 (fresh seeds 2060-2083, same test partition, disjoint): AVID -12.24% vs static, CI [-16.09,-8.69], 21/24 seeds better, Holm p 5.9e-6
Not the held-out case itself: held-out split definition/seeds/weights from Tirtha/Dhaya still needed.
