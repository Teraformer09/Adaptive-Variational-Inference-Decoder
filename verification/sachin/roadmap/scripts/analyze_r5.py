"""Label-noise robustness of the labeled-calibration rule (R5, added 5 Dec 2026, post-hoc, not pre-registered).
Usage: python3 -I analyze_r5.py DATA_DIR > results/r5_label_noise.md ; also writes DATA_DIR/r5_summary.json
Compares each (scenario, mode, labels, flip) cell with labels off (R2_L0) on the same seeds, paired bootstrap 95% CI."""
import json, gzip, os, sys, collections, numpy as np
D = sys.argv[1]
def rows(name):
    p = f"{D}/{name}.jsonl"; f = open(p) if os.path.exists(p) else gzip.open(p + ".gz", "rt")
    return [json.loads(l) for l in f]
r2 = [r for r in rows("r2") if not r["failed"]]; r5 = [r for r in rows("r5") if not r["failed"]]
nfail = sum(1 for r in rows("r5") if r["failed"])
ler = lambda r: r["raw_avid_z_failures"] / max(1, r["decoded_rtl_transactions"])
off = {(r["scenario"], r["mode"], r["seed"]): ler(r) for r in r2 if r["tag"] == "R2_L0"}
st = {(r["scenario"], r["seed"]): r["raw_static_b0_failures"] / max(1, r["decoded_rtl_transactions"]) for r in r2 if r["tag"] == "R2_L0"}
ref = {(r["tag"], r["scenario"], r["mode"], r["seed"]): (r["raw_avid_z_failures"], r["raw_static_b0_failures"]) for r in r2 if r["tag"] in ("R2_L256", "R2_L1024")}
# no-op check: flip 0 must equal R2 exactly
same = tot = 0
for r in r5:
    if r["tag"].endswith("_f0.0"):
        k = (r["tag"].replace("R5", "R2").replace("_f0.0", ""), r["scenario"], r["mode"], r["seed"]); tot += 1
        same += int(ref.get(k) == (r["raw_avid_z_failures"], r["raw_static_b0_failures"]))
rng = np.random.default_rng(0)
def ci(a, b):
    a, b = np.array(a), np.array(b); idx = rng.integers(0, len(a), (5000, len(a)))
    v = 100 * (b[idx].mean(1) / a[idx].mean(1) - 1); return 100 * (b.mean() / a.mean() - 1), np.percentile(v, [2.5, 97.5])
HOT = {"correlated_noise": 1 << 4, "alias_single_hot_matched": 1 << 4, "heldout_alias_single_08": (1 << 1) | (1 << 8), "heldout_multi_pair_12_67": (1 << 1) | (1 << 8)}
def veto_hot(r):
    v = (r.get("calibration") or {}).get("label_veto_mask") or 0
    return int((v & HOT[r["scenario"]]) == HOT[r["scenario"]])
cells = collections.defaultdict(list)
for r in r5:
    lab = int(r["tag"].split("_")[1][1:]); flip = float(r["tag"].split("_f")[1])
    cells[(r["scenario"], r["mode"], lab, flip)].append(r)
out = {"runs": len(r5), "failed": nfail, "noop_identical": [same, tot], "cells": {}}
print(f"# R5 label noise (post-hoc)\n\nruns {len(r5)}, failed {nfail}; flip 0 identical to R2: {same}/{tot}\n")
print("| scenario | mode | labels | flip | static | off | LER | vs off [95% CI] | vs static | veto at hot % |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k in sorted(cells):
    sc, mo, lab, fl = k; rs = sorted(cells[k], key=lambda r: r["seed"])
    a = [off[(sc, mo, r["seed"])] for r in rs]; b = [ler(r) for r in rs]; s = [st[(sc, r["seed"])] for r in rs]
    m, c = ci(a, b); ms = 100 * (np.mean(b) / np.mean(s) - 1); vh = 100 * np.mean([veto_hot(r) for r in rs])
    out["cells"]["|".join(map(str, k))] = dict(n=len(rs), static=100 * np.mean(s), off=100 * np.mean(a), ler=100 * np.mean(b), rel=m, lo=c[0], hi=c[1], rel_static=ms, veto_hot=vh)
    print(f"| {sc} | {mo} | {lab} | {fl} | {100*np.mean(s):.2f} | {100*np.mean(a):.2f} | {100*np.mean(b):.2f} | {m:+.1f}% [{c[0]:+.1f}, {c[1]:+.1f}] | {ms:+.1f}% | {vh:.0f} |")
json.dump(out, open(f"{D}/r5_summary.json", "w"), indent=1, default=float)
