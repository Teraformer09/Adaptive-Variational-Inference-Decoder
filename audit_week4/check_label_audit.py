#!/usr/bin/env python3
"""Rechecks AVID_label_audit_v1_v2.md from committed files only (standard library).
Run from the repo root at commit 1fc253a:  python3 check_label_audit.py"""
import collections, csv, gzip, io, json
from pathlib import Path

V1, V2 = Path("dataset/main"), Path("dataset/v2.0.0/main")

def text(folder, name):
    p = folder / name
    if p.exists():
        return io.StringIO(p.read_text(encoding="utf-8"))
    return io.StringIO(gzip.open(str(p) + ".gz", "rt", encoding="utf-8").read())

def parity(mask, qubits):
    return sum((int(mask) >> q) & 1 for q in qubits) % 2

t1 = list(csv.DictReader(text(V1, "avid_dq_truth_targets.csv")))
t2 = list(csv.DictReader(text(V2, "avid_dq_truth_targets.csv")))
assert [r["record_id"] for r in t1] == [r["record_id"] for r in t2]
print("rows", len(t1))
for name, rows, qz, qx in (("v1 on {0,1,2}/{0,3,6}", t1, (0, 1, 2), (0, 3, 6)),
                           ("v2 on {0,3,6}/{0,1,2}", t2, (0, 3, 6), (0, 1, 2))):
    z = sum(parity(r["err_z_mask"], qz) == int(r["logical_z"]) for r in rows)
    x = sum(parity(r["err_x_mask"], qx) == int(r["logical_x"]) for r in rows)
    print(f"{name}: logical_z matches {z}, logical_x matches {x}")
print("changed rows:", dict(collections.Counter(k for a, b in zip(t1, t2) for k in a if a[k] != b[k])))

for name, folder in (("v1", V1), ("v2", V2)):
    e = [json.loads(l) for l in text(folder, "avid_dq_true_theta_epochs.jsonl")]
    print(name, "static %.3f%%  Bayes floor %.3f%%" % tuple(
        100 * sum(x[k] for x in e) / len(e) for k in ("empirical_static_ler", "bayes_floor_ler")))

test = {r["record_id"] for r in csv.DictReader(text(V1, "avid_dq_inputs_shots.csv")) if r["partition"] == "test"}
for name, rows, res in (("v1", t1, "dataset"), ("v2", t2, "dataset/v2.0.0")):
    ones = [int(r["logical_z"]) for r in rows if r["record_id"] in test]
    print(f"{name} test rows {len(ones)}, share with logical_z=1: {100 * sum(ones) / len(ones):.3f}%")
    f = Path(res) / "wp5_six_model_ablation/results/track_b1_avid_dq_supervised.csv"
    for r in csv.DictReader(f.open()):
        print(f"    {r['model']:24s} {100 * float(r['z_ler']):.3f}%")
