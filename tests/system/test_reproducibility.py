"""Phase 9 system test (T95): Bit-exact reproducibility of simulator, hashes & script verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.reproduce_v4_experiments import verify_manifest
from simulation.runtime.simulation_orchestrator import simulate_v4_episode

CAL_D3 = "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_exact_replay_and_manifest_hash_verification(tmp_path: Path):
    ep1 = simulate_v4_episode(
        episode_id="t95_replay",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=9501,
        rounds=2,
        shots=32,
        zz_mean_hz=1.0e5,
        active_k_edges=2,
        timesteps=10,
    )
    ep2 = simulate_v4_episode(
        episode_id="t95_replay",
        distance=3,
        calibration_json=CAL_D3,
        master_seed=9501,
        rounds=2,
        shots=32,
        zz_mean_hz=1.0e5,
        active_k_edges=2,
        timesteps=10,
    )
    assert ep1.circuit_hash == ep2.circuit_hash
    assert ep1.syndrome_inference_dict == ep2.syndrome_inference_dict
    assert ep1.control_summary_by_round == ep2.control_summary_by_round
    assert ep1.provenance["derived_seeds"] == ep2.provenance["derived_seeds"]

    # Manifest verification detects both intact and tampered files.
    art = tmp_path / "artifact.json"
    data = b'{"ok":true}\n'
    art.write_bytes(data)
    good_sha = hashlib.sha256(data).hexdigest()
    mfile = tmp_path / "manifest.json"
    mfile.write_text(json.dumps({"artifacts": {str(art): good_sha}}), encoding="utf-8")
    ok, rows = verify_manifest(mfile)
    assert ok is True and rows[0]["status"] == "MATCH"

    art.write_bytes(b'{"ok":false}\n')
    ok_bad, rows_bad = verify_manifest(mfile)
    assert ok_bad is False and rows_bad[0]["status"] == "MISMATCH"
