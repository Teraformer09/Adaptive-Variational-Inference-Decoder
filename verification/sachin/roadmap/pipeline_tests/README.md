# Pipeline tests (independent challenge)

Five tests that the full AVID stack (L1 stimulus, L2 policy, L3 software loop, L4 bridge, L5 RTL) can be asked to run. The challenger writes the tests and the pass rules; the pipeline owner makes the stack run them. Rules are fixed in `PREREGISTRATION_PIPELINE.md` before any evaluation run. Python 3 and numpy only; nothing here imports the repository.

| File | Role |
|---|---|
| `exact_model.py` | exact reference: 21-mechanism model, scenarios, static and Bayes tables, exact LER, stimulus sampler, packet codec |
| `common.py` | result schema (docstring), paired bootstrap, verdicts, command line |
| `t1_matched_alias_trap.py` ... `t5_commit_invariants_rtl.py` | the five tests (`jobs` lists the required runs, `check` gives the verdict) |
| `stimulus.py` | writes replay packets plus a true-error sidecar for any scenario and seed |
| `adapter_daemon.py` | reference adapter: runs a jobs list on the repository's `avid_daemon` and writes `results.jsonl` (an example of the interface) |
| `manifest.py` | freeze tool: `create` records commit, tree and sha256 of tracked pipeline files, binaries and these tests (refuses a dirty tree or the wrong commit); `verify` compares; `reveal` checks the sealed seeds against the published commitment |
| `matrix.py` | runs T1 to T5 end to end on a frozen commit (verifies manifest and seed commitment first), writes `scorecard.md` and `acceptance_report.md`; `--dry-run` uses the public seeds |
| `selftest.py` | 18 positive and negative controls on synthetic pipelines (`python selftest.py`) |
| `BASELINE_current_stack.md` | what the five tests say about today's stack |
| `BASELINE_with_proposed_patches.md`, `proposed_patches/` | the same tests with two small proposed fixes applied (commit health metric, scheduler commit queue) and the patches themselves |

## Using a test
```
python t2_commit_delay_edge.py jobs --seed-base 7000 --n-seeds 5 --out t2.jobs.json    # what to run (public dry-run seeds)
<your pipeline runs t2.jobs.json and writes t2.results.jsonl>                         # one JSON record per run, schema in common.py
python t2_commit_delay_edge.py check --results t2.results.jsonl --expect fixed         # exit 0 PASS, 1 FAIL, 2 INCONCLUSIVE
```
Our daemon as a worked example: `python adapter_daemon.py t2.jobs.json t2.results.jsonl` (from the repository root; add `--rtl-bridge <native bridge>` for the RTL backend of T5).

## What a pipeline has to provide
Per run: failure counts of the adaptive controller and of the static decoder **scored against the true error**, the decoded-round count, `scoring_source` (`sidecar`, `generator_truth`, `static_output`, `seqno_bits` or `none`), the backend, its commit hash, and for T2/T5 the weight-bank commit count and a per-epoch trace (hw_epoch, checksums). T4 needs the pipeline to read a true-error sidecar and to refuse files without one. T5 needs a health flag when a scheduler never commits.

## Seeds
Public dry-run seeds 7000 to 7029 are for debugging. Evaluation seeds are a sealed block of 100 (commitment in the pre-registration) revealed after the pipeline commit is frozen. Calibration seeds are 20000 plus the evaluation seed.

## Checks that the tests themselves are sound
`python exact_model.py` reproduces the reference values (static 8.828 / 3.273 / 4.527%, optimal 4.055 / 3.250%, histogram identity 2.2e-16). `python selftest.py` must print `ALL AS EXPECTED`.

## Running the whole matrix on a frozen commit
```
python manifest.py create --repo REPO --frozen-commit HASH --out manifest.json --rtl-bridge PATH_TO_NATIVE_BRIDGE
python matrix.py --repo REPO --frozen-commit HASH --out OUT --seed-file SEALED.json --manifest manifest.json --adapter-extra "--rtl-bridge PATH_TO_NATIVE_BRIDGE"
python matrix.py --repo REPO --frozen-commit HASH --out OUT --dry-run          # debugging on public seeds 7000 to 7029
```
Dry run on this repository (commit fdb6555, public seeds, C++ mirror plus native Verilator bridge): T1 PASS, T2 FAIL, T3 PASS, T4 FAIL, T5 PASS. T2 fails because the stock scheduler loses commits (`--expect fixed`), T4 fails because replay is scored against the static decoder's output. Both are the defects the tests target; the patched stack is in `BASELINE_with_proposed_patches.md`.
