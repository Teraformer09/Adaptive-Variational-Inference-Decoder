"""Hash and manifest tool for a frozen pipeline commit.
  python manifest.py create --repo REPO --frozen-commit HASH --out manifest.json [--rtl-bridge PATH] [--extra FILE ...]
  python manifest.py verify --repo REPO --manifest manifest.json          (exit 0 identical, 1 differs)
  python manifest.py reveal --seed-file SEALED.json --commitment HASH     (checks the sealed seed block against the published commitment; exit 0/1)
create refuses to run if the working tree is dirty or HEAD is not the frozen commit.  The manifest records: git commit and tree, sha256 of
every tracked file in the pipeline directories (listed below), sha256 of the built binaries and checkpoints, tool versions, and the sha256 of the
test and pre-registration files used by the challenger.  Standard library only."""
import argparse, hashlib, json, os, platform, subprocess, sys

BINARIES = ["software/build_native/avid_daemon", "emulator/bridge/build/avid_cosim_bridge"]
HERE = os.path.dirname(os.path.abspath(__file__))
CHALLENGER_FILES = sorted(f for f in os.listdir(HERE) if f.endswith((".py", ".md")))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def git(repo, *a): return subprocess.check_output(["git", "-C", repo, *a], text=True).strip()


def tool(cmd):
    try: return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).splitlines()[0]
    except Exception: return None


def build(repo, rtl_bridge, extra):
    tracked = git(repo, "ls-files", "-z").split("\0")  # every tracked file, not a hand-picked list
    files = {p: sha(os.path.join(repo, p)) for p in tracked if p and os.path.isfile(os.path.join(repo, p))}
    bins = {p: sha(os.path.join(repo, p)) for p in BINARIES if os.path.exists(os.path.join(repo, p))}
    ck = os.environ.get("AVID_CHECKPOINT_PATH")   # the daemon loads this before the tracked default checkpoint
    return dict(
        git_commit=git(repo, "rev-parse", "HEAD"), git_tree=git(repo, "rev-parse", "HEAD^{tree}"),
        tracked_file_count=len(files), tracked_files=files, binaries=bins,
        inputs=dict(rtl_bridge=os.path.abspath(rtl_bridge) if rtl_bridge else None, extra=[os.path.abspath(p) for p in extra],
                    checkpoint_env=os.path.abspath(ck) if ck else None),
        rtl_bridge={os.path.abspath(rtl_bridge): sha(rtl_bridge)} if rtl_bridge else {},
        extra={os.path.abspath(p): sha(p) for p in extra},
        checkpoint_env={os.path.abspath(ck): sha(ck)} if ck else {},
        challenger_files={f: sha(os.path.join(HERE, f)) for f in CHALLENGER_FILES},
        tools={"python": platform.python_version(), "platform": platform.platform(), "cmake": tool(["cmake", "--version"]),
               "cc": tool(["cc", "--version"]), "verilator": tool(["verilator", "--version"])})


def cmd_create(a):
    head = git(a.repo, "rev-parse", "HEAD")
    if not head.startswith(a.frozen_commit) and not a.frozen_commit.startswith(head[:len(a.frozen_commit)]):
        print(f"REFUSED: HEAD is {head[:12]}, not the frozen commit {a.frozen_commit}"); return 1
    dirty = git(a.repo, "status", "--porcelain", "--untracked-files=no")
    if dirty: print("REFUSED: working tree has uncommitted changes to tracked files:\n" + dirty); return 1
    m = build(a.repo, a.rtl_bridge, a.extra)
    json.dump(m, open(a.out, "w"), indent=1, sort_keys=True)
    print(f"manifest {a.out}: commit {m['git_commit'][:12]}, {m['tracked_file_count']} tracked files, {len(m['binaries'])} binaries; "
          f"manifest sha256 {sha(a.out)}")
    return 0


def cmd_verify(a):
    old = json.load(open(a.manifest)); inp = old.get("inputs", {})   # the optional inputs are read back from the manifest
    new = build(a.repo, a.rtl_bridge or inp.get("rtl_bridge"), a.extra or inp.get("extra", []))
    bad = []
    for k in ("git_commit", "git_tree"):
        if old[k] != new[k]: bad.append(f"{k}: {old[k][:12]} != {new[k][:12]}")
    for sec in ("tracked_files", "binaries", "rtl_bridge", "extra", "checkpoint_env", "challenger_files"):
        for p in sorted(set(old[sec]) | set(new[sec])):
            if old[sec].get(p) != new[sec].get(p): bad.append(f"{sec}: {p} differs or is missing")
    print("IDENTICAL" if not bad else "DIFFERENT:\n  " + "\n  ".join(bad)); return 1 if bad else 0


def cmd_reveal(a):
    d = json.load(open(a.seed_file)); got = hashlib.sha256(f"{d['seed_base']}:{d['salt']}".encode()).hexdigest()
    ok = got == a.commitment
    print(f"sealed seed block: sha256 {got[:16]}... {'MATCHES' if ok else 'DOES NOT MATCH'} the commitment"); return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("create", "verify"):
        p = sub.add_parser(n); p.add_argument("--repo", required=True); p.add_argument("--rtl-bridge", default=None); p.add_argument("--extra", nargs="*", default=[])
        if n == "create": p.add_argument("--frozen-commit", required=True); p.add_argument("--out", required=True)
        else: p.add_argument("--manifest", required=True)
    r = sub.add_parser("reveal"); r.add_argument("--seed-file", required=True); r.add_argument("--commitment", required=True)
    a = ap.parse_args(); sys.exit({"create": cmd_create, "verify": cmd_verify, "reveal": cmd_reveal}[a.cmd](a))
