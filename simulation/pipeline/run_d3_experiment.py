"""Convenience runner for d=3 Stage 3 experiment (WP 3.5)."""

from __future__ import annotations

from pathlib import Path

from simulation.pipeline.run_hardware_pipeline import run_hardware_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    cal = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
    out = REPO_ROOT / "datasets/hardware/experiment_manifests/d3_stage3_verification.json"
    sha = run_hardware_pipeline(distance=3, calibration_json=cal, output_manifest=out, rounds=2, shots_per_seed=64)
    print(f"d=3 Stage 3 manifest sha256={sha[:16]}...")


if __name__ == "__main__":
    main()
