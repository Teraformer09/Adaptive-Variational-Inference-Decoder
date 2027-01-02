"""Runners for Stage 3 d=3, d=5, and hardware pipeline CLI (Layer 1 — WP 3.5)."""

from __future__ import annotations

import argparse
from pathlib import Path

from simulation.pipeline.experiment_orchestrator import run_stage3_experiment
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.manifests.provenance_writer import write_manifest_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_hardware_pipeline(
    *,
    distance: int,
    calibration_json: str | Path,
    output_manifest: str | Path,
    rounds: int = 2,
    shots_per_seed: int = 64,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
) -> str:
    cal = load_calibration_from_json(calibration_json)
    manifest = run_stage3_experiment(
        distance,
        cal,
        seeds=seeds,
        rounds=rounds,
        shots_per_seed=shots_per_seed,
    )
    return write_manifest_json(output_manifest, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="AVID Layer 1 Stage 3 Hardware Pipeline")
    parser.add_argument("--distance", type=int, choices=[3, 5], required=True)
    parser.add_argument("--calibration-json", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--shots-per-seed", type=int, default=64)
    args = parser.parse_args()
    sha = run_hardware_pipeline(
        distance=args.distance,
        calibration_json=args.calibration_json,
        output_manifest=args.output_manifest,
        rounds=args.rounds,
        shots_per_seed=args.shots_per_seed,
    )
    print(f"Wrote {args.output_manifest} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
