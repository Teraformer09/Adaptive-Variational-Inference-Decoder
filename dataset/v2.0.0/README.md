# avid-dq-v2.0.0
Fixes the swapped X/Z logical labels of `v1.0.0` (`logical_z`, `logical_x`, `joint_logical_class`, `ref_corr_z`, `ref_corr_x`, static LER).
Main dataset files are gzip-compressed; unpack with `gunzip -k main/*.gz`. `DATASET_MANIFEST.json` hashes are of the unpacked files.

## Verified Google Cloud Shell Execution (`WP1–WP5` + Verifier Reward @ `801e23d`)
- **`WP1–WP3`** (`scripts/run_avid_dq_gcs.sh`, `AVID_DQ_DURATION_SECONDS=0`): `57/57` passed (`0` skipped), byte-identical `avid_dq_inputs_shots.csv` (`6dd0c44a...`) & `avid_dq_truth_targets.csv` (`5032fcef...`).
- **`WP4`** (`scripts/run_wp4_google_validation_gcs.sh`): zero-skip PASS against Google Sycamore `Bauxitiego/surface-code-syndromes`.
- **`WP5`** (`scripts/run_wp5_six_model_ablation_gcs.sh`, PyTorch): `5/5` passed (`0` skipped).
- **5-Stage Verifier Reward Ablation** (`scripts/run_verifier_reward_ablation.py`): `arm3_full_5stage_2blk` `8.591% ± 0.044%` (bit-for-bit identical to local run, switch rate `0.252` vs `0.353` for `arm0`).
- **Track C (OOD Shift) & Track D (Same-Job Q7.8 Weight Adapters):** archived in `wp5_six_model_ablation/{track_c_ood_shift,track_d_weight_adapters}/`.
