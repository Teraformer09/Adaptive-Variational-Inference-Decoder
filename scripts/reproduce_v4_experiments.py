"""Reproduce AVID V4 ablation suites and verify manifest hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

from experiments.runners.run_ablation_suite import run_v4_ablation, write_v4_ablation_report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path) -> tuple[bool, List[Dict[str, str]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"Manifest {manifest_path} contains no 'artifacts' mapping")
    checks: List[Dict[str, str]] = []
    all_ok = True
    for rel_path, expected_sha in sorted(artifacts.items()):
        target = Path(rel_path)
        if not target.is_absolute():
            # Resolve relative to repo root first, then manifest directory.
            if not target.exists():
                alt = manifest_path.parent / rel_path
                if alt.exists():
                    target = alt
        if not target.is_file():
            all_ok = False
            checks.append({"path": rel_path, "status": "MISSING", "expected": expected_sha, "actual": ""})
            continue
        actual_sha = sha256_file(target)
        ok = actual_sha == expected_sha
        if not ok:
            all_ok = False
        checks.append(
            {
                "path": rel_path,
                "status": "MATCH" if ok else "MISMATCH",
                "expected": expected_sha,
                "actual": actual_sha,
            }
        )
    return all_ok, checks


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce AVID V4 ablation experiments or verify a manifest.")
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to a JSON experiment manifest whose artifact SHA-256 hashes should be verified.",
    )
    parser.add_argument(
        "--distance",
        type=int,
        choices=(3, 5),
        default=None,
        help="Optional single distance to run (default: both d=3 and d=5).",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=64)
    args = parser.parse_args(argv)

    if args.manifest is not None:
        mpath = Path(args.manifest)
        if not mpath.is_file():
            print(f"[FAIL] Manifest not found: {mpath}", file=sys.stderr)
            return 1
        ok, checks = verify_manifest(mpath)
        for row in checks:
            print(f"[{row['status']}] {row['path']} (expected={row['expected'][:12]}... actual={row['actual'][:12]}...)")
        return 0 if ok else 1

    targets = [
        (3, "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json", "reports/v4/v4_ablation_d3.json"),
        (5, "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json", "reports/v4/v4_ablation_d5.json"),
    ]
    if args.distance is not None:
        targets = [t for t in targets if t[0] == args.distance]

    for d, cal, out in targets:
        res = run_v4_ablation(
            distance=d,
            calibration_json=cal,
            train_seeds=(2026, 2027),
            eval_seeds=(3026, 3027, 3028),
            rounds=args.rounds,
            shots=args.shots,
        )
        sha = write_v4_ablation_report(out, res)
        print(
            f"d={d} sha={sha[:12]}... | "
            f"est(syn)={res['estimator_syndrome_only_attribution']['accuracy']:.3f} vs est(ctrl)={res['estimator_control_informed_attribution']['accuracy']:.3f} | "
            f"QL(syn)={res['q_learning_syndrome_only_attribution']['accuracy']:.3f} vs QL(ctrl)={res['q_learning_control_informed_attribution']['accuracy']:.3f} | "
            f"R2D2(syn)={res['r2d2_syndrome_only_attribution']['accuracy']:.3f} vs R2D2(ctrl)={res['r2d2_control_informed_attribution']['accuracy']:.3f} | "
            f"Z-LER static={res['decoder_z_ler_means']['static_baseline']:.4f} syn={res['decoder_z_ler_means']['adaptive_syndrome_only']:.4f} ctrl={res['decoder_z_ler_means']['adaptive_control_informed']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
