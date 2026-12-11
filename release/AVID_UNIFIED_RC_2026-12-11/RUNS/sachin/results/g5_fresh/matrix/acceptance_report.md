# Acceptance report

- pipeline commit: `282d616f1a330f72b4e66294ca5551c44e773224`
- mode: evaluation (sealed block 124815..+99)
- date: 2026-12-11 06:15
- expectation for T2: fixed

## Checks performed
- manifest verify: IDENTICAL
- seed commitment: sealed seed block: sha256 025ff0e3f42bbb28... MATCHES the commitment
- T1 adapter: 180 records written, 0 failed, pipeline_commit 282d616
- T2 adapter: 70 records written, 0 failed, pipeline_commit 282d616
- T3 adapter: 400 records written, 0 failed, pipeline_commit 282d616
- T4 adapter: 180 records written, 0 failed, pipeline_commit 282d616
- T5 adapter: 40 records written, 0 failed, pipeline_commit 282d616

## Verdicts (unedited checker output)
### T1: PASS
```
T1: matched alias trap
  [PASS        ] C1 same histogram: exact model: max |dP(s)| = 2.2e-16 (limit 1e-9)
  [PASS        ] C2 truth scoring: scoring sources ['sidecar']
  [PASS        ] C3 static LER correlated_noise: measured 8.927% vs exact 8.828% (z = +1.2, limit 4)
  [PASS        ] C3 static LER alias_single_hot_matched: measured 3.265% vs exact 3.273% (z = -0.2, limit 4)
  [PASS        ] C4 pair gain joint_dp_proj: -50.3% [-51.6, -49.0], rule: upper CI < -30%, n = 30
  [PASS        ] C4 pair gain avid_r2d2: -50.6% [-52.2, -48.8], rule: upper CI < -30%, n = 30
  [PASS        ] C5 single harm joint_dp_proj: +204.3% [+196.8, +212.4], rule: lower CI > +100%, n = 30
  [PASS        ] C5 single harm avid_r2d2: +205.6% [+196.7, +215.1], rule: lower CI > +100%, n = 30
  => PASS
```
### T2: PASS
```
T2: commit delay vs window (expect fixed)
  [PASS        ] W=256 D=0 commits normal: commits 38-40 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=256 commits normal: commits 37-39 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=257 commits land (fixed): commits 37-39 (need >= 35 = zero-delay minimum 38 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=512 commits land (fixed): commits 36-38 (need >= 35 = zero-delay minimum 38 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=769 commits land (fixed): commits 36-37 (need >= 33 = zero-delay minimum 38 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=1500 commits land (fixed): commits 33-34 (need >= 31 = zero-delay minimum 38 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=5000 commits land (fixed): commits 22-23 (need >= 17 = zero-delay minimum 38 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=1024 D=0 commits normal: commits 11-11 of 10 epochs (need >= 5)
  [PASS        ] W=1024 D=1024 commits normal: commits 10-10 of 10 epochs (need >= 5)
  [PASS        ] W=1024 D=1025 commits land (fixed): commits 10-10 (need >= 8 = zero-delay minimum 11 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=1024 D=1500 commits land (fixed): commits 10-10 (need >= 8 = zero-delay minimum 11 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=1024 D=2048 commits land (fixed): commits 9-9 (need >= 8 = zero-delay minimum 11 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=1024 D=3073 commits land (fixed): commits 8-8 (need >= 6 = zero-delay minimum 11 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=1024 D=5000 commits land (fixed): commits 7-7 (need >= 5 = zero-delay minimum 11 - ceil(D/W) in flight - 1), adaptive differs from static: True
  => PASS
```
### T3: PASS
```
T3: label veto on held-out aliases (G3)
  [PASS        ] C1 truth scoring: scoring sources ['sidecar']
  [PASS        ] C2 calibration seeds disjoint: recorded and different from every evaluation seed
  [PASS        ] C3 static LER heldout_alias_single_08: measured 4.571% vs exact 4.527% (z = +0.9, limit 4)
  [PASS        ] C3 static LER heldout_multi_pair_12_67: measured 15.366% vs exact 15.455% (z = -1.1, limit 4)
  [PASS        ] C4 heldout_alias_single_08 joint_dp_proj: -66.8% [-68.3, -65.3] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_alias_single_08 avid_r2d2: -40.0% [-42.5, -37.3] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 joint_dp_proj: -8.0% [-10.9, -5.4] (98.75% interval), rule upper < +2%, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 avid_r2d2: -7.2% [-9.5, -5.0] (98.75% interval), rule upper < +2%, n = 50
  => PASS
```
### T4: PASS
```
T4: truth scoring in replay
  [PASS        ] C1 replayed the intended file: every record carries the file hash (compare with the jobs list)
  [PASS        ] C2 sidecar scoring: static LER 8.927% vs exact 8.828% (z = +1.2, limit 4, n=122880)
  [PASS        ] C3 zeros refused: all 60 runs refused to score
  [PASS        ] C3 seqno refused: all 60 runs refused to score
  => PASS
```
### T5: PASS
```
T5: commit invariants, health check, RTL equivalence
  [PASS        ] I1 hw_epoch monotone, +1 max: 0 of 40 traced runs violate it
  [PASS        ] I2 checksum chain: 0 unaccounted weight changes (checksum changed with no epoch advance); 1052 changes are explained by a commit landing between epochs, which the trace does not record
  [PASS        ] I3 landed commits counted: 0 of 40 traced runs: weight_bank_commits differs from the final hw_epoch by more than the commits that can land after the last trace entry
  [PASS        ] I4 silent failure flagged: no run lost all its commits
  [PASS        ] I5 RTL equals reference: 0 of 20 paired runs differ
  [PASS        ] I6 core cycles K=3: values [17.0]
  => PASS
```

## File hashes
- t1/results.jsonl sha256 4c6f956a7e23048940d4894a8b6e4204e93219136aa215ac772d67c3b038fa87
- t2/results.jsonl sha256 35b1134c2995a7e7320b50160a696e83647b638f056766981c4581eba64c211e
- t3/results.jsonl sha256 cd4f790cee6dab4b99f0247c9d811e13c24d201ac631df175f9ae96ee674991a
- t4/results.jsonl sha256 1a01b1c1e15132eecd4444798d518bf5a41fe26c5f527b563ef2040029f681bf
- t5/results.jsonl sha256 f1538db39bc059b91a187c0ee362f93e5de2ca436072d95d1e6b62d3c2bcdc77
