"""Fresh-seed matrix runner and scorecard generator.
  python matrix.py --repo REPO --frozen-commit HASH --out OUTDIR --dry-run                       (public seeds 7000.., debugging only)
  python matrix.py --repo REPO --frozen-commit HASH --out OUTDIR --seed-file SEALED.json --manifest manifest.json   (evaluation)
Steps: (1) verify the manifest against the repository (evaluation only), (2) verify the sealed seed block against the published commitment,
(3) for T1..T5 write the jobs list, run the pipeline adapter, check the results, (4) write verdicts, scorecard.md and acceptance_report.md.
The adapter is any command that takes `jobs.json results.jsonl` (default: adapter_daemon.py, the reference adapter).  Nothing here edits a verdict.
Each test needs at least the seed counts below; the sealed block has 100 consecutive seeds."""
import argparse, collections, hashlib, json, os, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
COMMITMENT = "ad1ee87b32897b2bd7308f8907f85db1fe8fd3f7069141a0990cbbc4a94428e4"
TESTS = [("T1", "t1_matched_alias_trap.py", 30), ("T2", "t2_commit_delay_edge.py", 5), ("T3", "t3_label_veto_heldout.py", 50),
         ("T4", "t4_truth_scoring.py", 30), ("T5", "t5_commit_invariants_rtl.py", 5)]


def sh(cmd, **kw): return subprocess.run(cmd, capture_output=True, text=True, **kw)


def parse_adapter_opts(args_list):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--rtl-bridge", default=None)
    p.add_argument("--bridge", default=None)
    p.add_argument("--daemon", default=None)
    opts, _ = p.parse_known_args(args_list)
    return opts


def run_identity(item, backend):
    return (
        item.get("test"), item.get("scenario"), item.get("mode"), item.get("seed"),
        item.get("window"), item.get("commit_delay", 0), item.get("labels", 0),
        item.get("kind"), "verilator_rtl" if backend == "verilator_rtl" else "reference",
    )


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--frozen-commit", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--seed-file"); ap.add_argument("--manifest"); ap.add_argument("--commitment", default=COMMITMENT, help="published sha256 commitment of the seed block (a rerun uses a new one)")
    ap.add_argument("--adapter", default=os.path.join(HERE, "adapter_daemon.py")); ap.add_argument("--adapter-extra", default="", help="extra adapter arguments")
    ap.add_argument("--rtl-bridge", default=None, help="explicit Verilator RTL bridge binary passed to adapter and manifest verify")
    ap.add_argument("--include-rtl", action="store_true", help="include verilator_rtl backend runs cleanly without relying on --adapter-extra flags")
    ap.add_argument("--expect", choices=["stock", "fixed"], default="fixed"); ap.add_argument("--only", default=None, help="comma list, e.g. T1,T3")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    adapter_args = shlex.split(a.adapter_extra)
    ad_opts = parse_adapter_opts(adapter_args)
    if a.rtl_bridge and ad_opts.rtl_bridge and os.path.abspath(a.rtl_bridge) != os.path.abspath(ad_opts.rtl_bridge):
        sys.exit(f"REFUSED: conflicting --rtl-bridge ({a.rtl_bridge}) vs --adapter-extra ({ad_opts.rtl_bridge})")
    eff_rtl_bridge = a.rtl_bridge or ad_opts.rtl_bridge
    if a.rtl_bridge and not ad_opts.rtl_bridge:
        adapter_args = adapter_args + ["--rtl-bridge", a.rtl_bridge]
    rtl_on = bool(a.include_rtl or eff_rtl_bridge is not None)
    log = []; head = sh(["git", "-C", a.repo, "rev-parse", "HEAD"]).stdout.strip()
    if not head.startswith(a.frozen_commit): sys.exit(f"REFUSED: repo HEAD {head[:12]} is not the frozen commit {a.frozen_commit}")
    if a.dry_run:
        seed_base, mode = 7000, "dry-run (public seeds, not an evaluation)"
    else:
        if not (a.seed_file and a.manifest): sys.exit("evaluation needs --seed-file and --manifest (or use --dry-run)")
        if os.listdir(a.out): sys.exit("REFUSED: evaluation needs a fresh, empty output directory (no earlier results may be present)")
        vcmd = [sys.executable, os.path.join(HERE, "manifest.py"), "verify", "--repo", a.repo, "--manifest", a.manifest]
        if eff_rtl_bridge: vcmd += ["--rtl-bridge", eff_rtl_bridge]
        v = sh(vcmd); log.append(("manifest verify", v.stdout.strip()))
        if v.returncode: sys.exit("REFUSED: repository differs from the frozen manifest\n" + v.stdout)
        man_data = json.load(open(a.manifest))
        man_hashes = {os.path.abspath(os.path.join(a.repo, k)): h for k, h in man_data.get("binaries", {}).items()}
        man_hashes.update({os.path.abspath(p): h for p, h in man_data.get("extra", {}).items()})
        for opt_name, opt_val in (("--bridge", ad_opts.bridge), ("--daemon", ad_opts.daemon)):
            if opt_val:
                cands = [os.path.abspath(opt_val), os.path.abspath(os.path.join(a.repo, opt_val))]
                ap_val = next((p for p in cands if p in man_hashes and os.path.isfile(p)), None)
                if ap_val is None:
                    sys.exit(f"REFUSED: adapter {opt_name}={opt_val} is not recorded in the frozen manifest")
                got_h = hashlib.sha256(open(ap_val, "rb").read()).hexdigest()
                if got_h != man_hashes[ap_val]:
                    sys.exit(f"REFUSED: adapter {opt_name}={ap_val} sha256 differs from the frozen manifest")
        r = sh([sys.executable, os.path.join(HERE, "manifest.py"), "reveal", "--seed-file", a.seed_file, "--commitment", a.commitment]); log.append(("seed commitment", r.stdout.strip()))
        if r.returncode: sys.exit("REFUSED: sealed seeds do not match the published commitment\n" + r.stdout)
        seed_base, mode = json.load(open(a.seed_file))["seed_base"], f"evaluation (sealed block {json.load(open(a.seed_file))['seed_base']}..+99)"
    wanted = set(a.only.split(",")) if a.only else None
    rows = []
    ad_env = os.environ.copy(); ad_env["AVID_INCLUDE_RTL"] = "1" if rtl_on else "0"
    for tid, script, n in TESTS:
        if wanted and tid not in wanted: continue
        d = os.path.join(a.out, tid.lower()); os.makedirs(d, exist_ok=True); jobs, res, ver = (os.path.join(d, f) for f in ("jobs.json", "results.jsonl", "verdict.json"))
        t0 = time.time()
        for f in (jobs, res, ver, os.path.join(d, "verdict.txt")):
            if os.path.exists(f): os.remove(f)          # nothing from an earlier invocation may be scored
        jn = n if not a.dry_run else min(n, 30)         # public dry-run seeds are 7000 to 7029
        jcmd = [sys.executable, os.path.join(HERE, script), "jobs", "--seed-base", str(seed_base), "--n-seeds", str(jn), "--out", jobs]
        if tid == "T4": jcmd += ["--stim-dir", os.path.join(a.out, "stimulus")]
        sh(jcmd, check=True)
        jl = json.load(open(jobs))
        for j in jl:
            j["backends"] = [b for b in j.get("backends", ["reference"]) if b != "verilator_rtl" or rtl_on]
        json.dump(jl, open(jobs, "w"), indent=1)
        exp_ids = collections.Counter(run_identity(j, b) for j in jl for b in j["backends"])
        expected = sum(exp_ids.values())
        ad = sh([sys.executable, a.adapter, jobs, res, "--repo", a.repo] + adapter_args, env=ad_env)
        log.append((f"{tid} adapter", ad.stdout.strip().splitlines()[-1] if ad.stdout.strip() else ad.stderr[-200:]))
        def rej(msg): rows.append((tid, "INCONCLUSIVE", msg, 2, round(time.time() - t0)))
        if ad.returncode != 0 or not os.path.exists(res): rej(f"adapter failed (exit {ad.returncode}); no result is scored"); continue
        recs = [json.loads(l) for l in open(res) if l.strip()]
        got_ids = collections.Counter(run_identity(r, r.get("backend")) for r in recs)
        if len(recs) != expected or got_ids != exp_ids:
            missing = sum((exp_ids - got_ids).values())
            extra = sum((got_ids - exp_ids).values())
            rej(f"run identity mismatch ({len(recs)}/{expected} records; {missing} missing, {extra} duplicated/unexpected)"); continue
        isid = lambda c: isinstance(c, str) and len(c) >= 7 and all(ch in "0123456789abcdef" for ch in c) and head.startswith(c)
        bad_c = sorted({str(r.get("pipeline_commit")) for r in recs if not isid(r.get("pipeline_commit"))})
        bad_s = sorted({r["seed"] for r in recs if not (seed_base <= r["seed"] < seed_base + 100)})
        if bad_c or bad_s: rej(f"results rejected: pipeline_commit values {bad_c} not the frozen commit; seeds {bad_s[:5]} outside the block"); continue
        if tid == "T4":
            want = {(j["seed"], j["mode"], j.get("kind")): j.get("stimulus_sha256") for j in jl}
            bad_h = [r for r in recs if want.get((r["seed"], r["mode"], r.get("kind"))) != r.get("stimulus_sha256")]
            if bad_h: rej(f"{len(bad_h)} T4 records carry a stimulus_sha256 different from their job's file"); continue
        ck = sh([sys.executable, os.path.join(HERE, script), "check", "--results", res, "--json", ver] + ([ "--expect", a.expect] if tid == "T2" else []))
        open(os.path.join(d, "verdict.txt"), "w").write(ck.stdout)
        rows.append((tid, {0: "PASS", 1: "FAIL", 2: "INCONCLUSIVE"}.get(ck.returncode, "ERROR"), ck.stdout.strip(), ck.returncode, round(time.time() - t0)))
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    sc = [f"# Scorecard\n", f"- pipeline commit: `{head}`", f"- mode: {mode}", f"- date: {time.strftime('%Y-%m-%d %H:%M')}", f"- expectation for T2: {a.expect}", "",
          "| test | verdict | seconds |", "|---|---|---|"] + [f"| {t} | {s} | {sec} |" for t, s, _, _, sec in rows]
    acc = ["# Acceptance report", ""] + sc[1:5] + ["", "## Checks performed"] + [f"- {k}: {v}" for k, v in log] + ["", "## Verdicts (unedited checker output)"]
    for t, s, txt, *_ in rows: acc += [f"### {t}: {s}", "```", txt, "```"]
    acc += ["", "## File hashes"] + [f"- {t.lower()}/results.jsonl sha256 {sha(os.path.join(a.out, t.lower(), 'results.jsonl'))}" for t, *_ in rows if os.path.exists(os.path.join(a.out, t.lower(), 'results.jsonl'))]
    open(os.path.join(a.out, "scorecard.md"), "w").write("\n".join(sc) + "\n"); open(os.path.join(a.out, "acceptance_report.md"), "w").write("\n".join(acc) + "\n")
    print("\n".join(sc)); sys.exit(0 if all(r[3] == 0 for r in rows) else 1)


main()
