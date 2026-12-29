"""WP 2.5 / Gates G4–G5 — d=5 Pulse <-> Aer <-> Runtime Co-Dependency Tests."""

from __future__ import annotations

from pathlib import Path

from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.cross_path.cross_path_validator import run_cross_path_validation
from simulation.stimulus.hardware.manifests.provenance_writer import write_manifest_json

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d5_pulse_runtime_aer_codependency_and_manifest(tmp_path: Path) -> None:
    cal = load_calibration_from_json(FIXTURE_D5)
    bundle = run_cross_path_validation(
        5,
        cal,
        rounds=2,
        shots=128,
        seed=2026,
        zz_hz=2.5e5,
        xx_hz=4.0e4,
        xz_hz=2.0e4,
        max_pulse_edges=4,
        timesteps=24,
        runtime_dry_run=True,
    )
    assert bundle.distance == 5
    assert bundle.mean_twirled_infidelity > 0.0
    assert bundle.runtime_status == "INCONCLUSIVE"
    assert len(bundle.collector_summary["pulse simulation"]) == 4
    assert len(bundle.collector_summary["hardware-informed simulation"]) == 2
    assert len(bundle.collector_summary["hardware"]) == 1

    hashes = {r["circuit_hash"] for r in bundle.experiment_manifest["execution_results"]}
    assert len(hashes) == 1

    out_file = tmp_path / "d5_manifest.json"
    sha = write_manifest_json(out_file, bundle.experiment_manifest)
    assert len(sha) == 64
    assert out_file.exists()
