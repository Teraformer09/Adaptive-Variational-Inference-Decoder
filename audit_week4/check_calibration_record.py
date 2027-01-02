"""Reproduce AVID_calibration_record.md. Run from the repo root at 1fc253a.
C1-C6 read stored results; C7 reads the log of your own Task 17 rerun."""
import collections, csv, gzip, json, subprocess
from pathlib import Path

def mean(v): return sum(v) / len(v)

print("== C1 trace (verifies the stored trace; does not rerun the decoder)")
r = subprocess.run(["bash", "calibration_to_correction_trace/check_trace.sh"], capture_output=True, text=True)
print("check_trace.sh:", "PASSED" if r.returncode == 0 else "FAILED\n" + r.stdout[-800:] + r.stderr[-800:])

print("\n== C2, C3 pair projection (mean of 30 stored trials: mode B -> mode D)")
t = list(csv.DictReader(open("reports/v3_evidence_report/data/project_pairs_180trials.csv")))
for tag, s in (("C2", "heldout_multi_pair_12_67"), ("C3", "alias_single_hot_matched")):
    q = [x for x in t if x["scenario"] == s]
    a, b, st = (mean([float(x[k]) for x in q]) for k in ("mode_b_ler_pct", "mode_d_ler_pct", "static_ler_pct"))
    print(f"{tag} {s}: {a:.2f}% -> {b:.2f}%  static {st:.2f}%  n={len(q)}")

print("\n== C4 veto, 256 labels vs none, held-out single (50 seeds)")
g = collections.defaultdict(dict)
for l in gzip.open("verification/sachin/roadmap/data/r2.jsonl.gz", "rt"):
    x = json.loads(l)
    if x["scenario"] == "heldout_alias_single_08" and x["tag"] in ("R2_L0", "R2_L256"):
        g[x["mode"], x["tag"]][x["seed"]] = x["logical_error_rate"]
for m in ("joint_dp_proj", "avid_r2d2"):
    a, b = g[m, "R2_L0"], g[m, "R2_L256"]
    a0, b0 = mean(list(a.values())), mean(list(b.values()))
    print(f"C4 {m}: {100*a0:.2f}% -> {100*b0:.2f}%  change {100*(b0/a0-1):+.1f}%  n={len(a)},{len(b)}")

print("\n== C5 calibration rules, matched single, R2D2 (30 seeds)")
rows = json.load(open("release/AVID_UNIFIED_RC_2026-12-11/RUNS/sachin/logs/rules_raw.json"))
for rule in ("veto", "hybrid_ab"):
    q = [x for x in rows if x[:3] == ["alias_single_hot_matched", "avid_r2d2", rule]]
    n = sum(x[6] for x in q)
    print(f"C5 {rule}: {100*sum(x[4] for x in q)/n:.3f}%  static {100*sum(x[5] for x in q)/n:.3f}%  n={len(q)}")

print("\n== C6 calibrated vs uncalibrated (#47): mean LER %")
g = collections.defaultdict(list)
p = "release/AVID_UNIFIED_RC_2026-12-18/HANDOVER_WEEK3/calibrated_r2d2_regression/results.jsonl"
for l in open(p):
    x = json.loads(l)
    g[x["scenario"], x["mode_key"]].append(100 * x["logical_error_rate"])
for (s, m), v in sorted(g.items()):
    if "r2d2" in m:
        print(f"C6 {s:26} {m:28} {mean(v):7.3f}  n={len(v)}")

print("\n== C7 Task 17 (from ~/task17_label_check.log)")
log = Path.home() / "task17_label_check.log"
print(log.read_text() if log.exists() else "log not found: run audit_week3/task17_label_check.sh first")
