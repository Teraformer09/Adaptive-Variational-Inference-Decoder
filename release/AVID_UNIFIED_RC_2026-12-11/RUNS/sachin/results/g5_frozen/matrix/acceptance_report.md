# Acceptance report

- pipeline commit: `282d616f1a330f72b4e66294ca5551c44e773224`
- mode: evaluation (sealed block 8200..+99)
- date: 2026-12-11 06:13
- expectation for T2: fixed

## Checks performed
- manifest verify: IDENTICAL
- seed commitment: sealed seed block: sha256 868074664de911df... MATCHES the commitment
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
  [PASS        ] C3 static LER correlated_noise: measured 8.739% vs exact 8.828% (z = -1.1, limit 4)
  [PASS        ] C3 static LER alias_single_hot_matched: measured 3.233% vs exact 3.273% (z = -0.8, limit 4)
  [PASS        ] C4 pair gain joint_dp_proj: -49.1% [-50.6, -47.6], rule: upper CI < -30%, n = 30
  [PASS        ] C4 pair gain avid_r2d2: -49.1% [-50.5, -47.7], rule: upper CI < -30%, n = 30
  [PASS        ] C5 single harm joint_dp_proj: +204.0% [+195.1, +213.4], rule: lower CI > +100%, n = 30
  [PASS        ] C5 single harm avid_r2d2: +207.0% [+196.8, +217.7], rule: lower CI > +100%, n = 30
  => PASS
```
### T2: PASS
```
T2: commit delay vs window (expect fixed)
  [PASS        ] W=256 D=0 commits normal: commits 37-41 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=256 commits normal: commits 36-41 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=257 commits land (fixed): commits 36-41 (need >= 34 = zero-delay minimum 37 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=512 commits land (fixed): commits 35-40 (need >= 34 = zero-delay minimum 37 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=769 commits land (fixed): commits 34-39 (need >= 32 = zero-delay minimum 37 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=1500 commits land (fixed): commits 32-36 (need >= 30 = zero-delay minimum 37 - ceil(D/W) in flight - 1), adaptive differs from static: True
  [PASS        ] W=256 D=5000 commits land (fixed): commits 21-23 (need >= 16 = zero-delay minimum 37 - ceil(D/W) in flight - 1), adaptive differs from static: True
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
  [PASS        ] C3 static LER heldout_alias_single_08: measured 4.494% vs exact 4.527% (z = -0.7, limit 4)
  [PASS        ] C3 static LER heldout_multi_pair_12_67: measured 15.418% vs exact 15.455% (z = -0.5, limit 4)
  [PASS        ] C4 heldout_alias_single_08 joint_dp_proj: -65.5% [-67.5, -62.7] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_alias_single_08 avid_r2d2: -36.9% [-39.4, -34.1] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 joint_dp_proj: -8.7% [-12.3, -5.2] (98.75% interval), rule upper < +2%, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 avid_r2d2: -8.1% [-11.7, -4.8] (98.75% interval), rule upper < +2%, n = 50
  => PASS
```
### T4: PASS
```
T4: truth scoring in replay
  [PASS        ] C1 replayed the intended file: every record carries the file hash (compare with the jobs list)
  [PASS        ] C2 sidecar scoring: static LER 8.739% vs exact 8.828% (z = -1.1, limit 4, n=122880)
  [PASS        ] C3 zeros refused: all 60 runs refused to score
  [PASS        ] C3 seqno refused: all 60 runs refused to score
  => PASS
```
### T5: PASS
```
T5: commit invariants, health check, RTL equivalence
  [PASS        ] I1 hw_epoch monotone, +1 max: 0 of 40 traced runs violate it
  [PASS        ] I2 checksum chain: 0 unaccounted weight changes (checksum changed with no epoch advance); 1048 changes are explained by a commit landing between epochs, which the trace does not record
  [PASS        ] I3 landed commits counted: 0 of 40 traced runs: weight_bank_commits differs from the final hw_epoch by more than the commits that can land after the last trace entry
  [PASS        ] I4 silent failure flagged: no run lost all its commits
  [PASS        ] I5 RTL equals reference: 0 of 20 paired runs differ
  [PASS        ] I6 core cycles K=3: values [17.0]
  => PASS
```

## File hashes
- t1/results.jsonl sha256 271e9376ffb9cdbcc9425b8fabc85602725a704db5d16ae39f017e662b5af146
- t2/results.jsonl sha256 4c1b721249bac0a0ac10b526eb94805b72055de968efc538fc5a30bf68095c4d
- t3/results.jsonl sha256 c874233972adb1331a5f97ec152cc48bf1c0b0225d253571826071080a4e331d
- t4/results.jsonl sha256 425d8e62021fed9ff7bdb76a1baa64ab644e727840d3b6011a8b065ff6df9798
- t5/results.jsonl sha256 0b288f2fa8ba9a59f35dec47a7be026a1ca5c77fdd4ed1d64d2f403211f4828c
