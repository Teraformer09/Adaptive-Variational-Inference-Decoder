"""Validate canonical d=3 and d=5 code profiles (AVID V4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from architecture.code_model.code_validator import validate_code_profile
from simulation.reference.code_model.code_registry import load_code_profile


def validate_profiles(distances: List[int]) -> tuple[bool, List[Dict[str, object]]]:
    results: List[Dict[str, object]] = []
    all_ok = True
    for d in distances:
        p = load_code_profile(d)
        rep = validate_code_profile(p.code)
        ok = bool(rep.get("all_checks_passed", False))
        all_ok = all_ok and ok
        results.append(
            {
                "distance": d,
                "profile_hash": p.profile_hash,
                "all_checks_passed": ok,
                "rank_Hx": rep.get("rank_Hx"),
                "rank_Hz": rep.get("rank_Hz"),
                "k": rep.get("k"),
                "errors": rep.get("errors", []),
            }
        )
    return all_ok, results


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate AVID V4 surface-code profiles.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Validate all canonical code profiles (d=3 and d=5).",
    )
    parser.add_argument(
        "--distance",
        type=int,
        action="append",
        choices=(3, 5),
        help="Validate specific distance(s). Defaults to all when omitted.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON diagnostics.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=None,
        help="Optional path to write JSON validation report.",
    )
    args = parser.parse_args(argv)

    distances = [3, 5] if (args.all or not args.distance) else sorted(set(args.distance))
    all_ok, results = validate_profiles(distances)

    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"all_ok": all_ok, "profiles": results}, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps({"all_ok": all_ok, "profiles": results}, indent=2))
    else:
        for r in results:
            tag = "PASS" if r["all_checks_passed"] else "FAIL"
            print(
                f"[{tag}] d={r['distance']} profile_hash={r['profile_hash']} "
                f"ranks=({r['rank_Hx']},{r['rank_Hz']}) k={r['k']}"
            )
            if r["errors"]:
                print(f"       errors={r['errors']}", file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
