V2 check of the hot-pair vs hot-single (alias) trap. Repo: chasinrukup/Adaptive-Variational-Inference-Decoder
Layer 3 daemon at b49d0ea, Layer 4 bridge at 190b206 built with native Verilator 5.020 (avid_cosim_bridge). Patch: v2_daemon_alias_single_hot.diff (adds scenario alias_single_hot, same as V1 patch).
Run: python3 run_v2_batch.py correlated_noise,alias_single_hot static,joint_dp_proj 2026,...,2035 4096 256 v2_runs.json
Result (10 seeds, 4096 rounds, window 256, LER mean +- 95% half-width):
  correlated_noise   static 8.87 +- 0.26   joint_dp_proj 4.58 +- 0.21
  alias_single_hot   static 3.28 +- 0.25   joint_dp_proj 9.27 +- 0.32
NOT tested: the V2 82-D R2D2 policy (310,720 B checkpoint). The Layer 3 daemon only loads the V1 157,984 B format; the V2 policy runs only in layer5/research_tests (closed loop).
Replay note: avid_daemon.cpp line ~1086 sets the replay "true error" to decode_static_b0_z_d3(syndrome), i.e. the static decoder's own LUT output.
