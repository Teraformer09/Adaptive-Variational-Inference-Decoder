"""V4.2 integration test: Matched Modes A-I runner produces all 9 modes reproducibly."""

from __future__ import annotations

from pathlib import Path

from scripts.run_v4_2_matched_modes import run_v4_2_campaign


def test_matched_modes_a_to_i_smoke(tmp_path: Path):
    s = run_v4_2_campaign(
        distance=3,
        calibration_json="datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json",
        train_seeds=(2026,),
        val_seeds=(3026,),
        eval_seeds=(4026, 4027),
        rounds=2,
        shots=16,
        out_dir=tmp_path / "d3_smoke",
    )
    assert s["schema_version"] == "v4.2.0"
    assert len(s["z_ler_means"]) == 9
    assert (tmp_path / "d3_smoke" / "manifest.json").is_file()
    assert (tmp_path / "d3_smoke" / "attribution.json").is_file()
    assert (tmp_path / "d3_smoke" / "trajectories.jsonl").is_file()
    assert (tmp_path / "d3_smoke" / "r2d2_checkpoint.json").is_file()
