"""Real unit/CLI checks for Phase 6/9 contracts, experiment configs, runners & scripts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import yaml

from experiments.evaluation.adaptation_metrics import summarize_commit_log
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from experiments.evaluation.mechanism_attribution import compute_mechanism_attribution
from experiments.evaluation.statistical_analysis import holm_bonferroni, wilson_95
from experiments.runners.run_memory_experiment import run_memory_experiment
from experiments.runners.run_noise_regime_experiment import run_noise_regime_episodes
from experiments.runners.run_ablation_suite import run_v4_ablation
from scripts.validate_code_profiles import validate_profiles
from scripts.reproduce_v4_experiments import verify_manifest
from simulation.reference.code_model.code_registry import load_code_profile
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_control_observation_contract_and_experiment_configs():
    contract = yaml.safe_load((REPO_ROOT / "architecture/contracts/control_observation_v1.yaml").read_text(encoding="utf-8"))
    assert contract["contract_id"] == "control_observation_v1"
    assert "streams" in contract

    for name, exp_d, exp_adapt, exp_ctrl in (
        ("d3_static.yaml", 3, False, False),
        ("d3_control_adaptive.yaml", 3, True, True),
        ("d5_static.yaml", 5, False, False),
        ("d5_control_adaptive.yaml", 5, True, True),
    ):
        cfg = yaml.safe_load((REPO_ROOT / "experiments/configurations" / name).read_text(encoding="utf-8"))
        assert cfg["distance"] == exp_d
        assert cfg["adaptive"] is exp_adapt
        assert cfg["enable_control"] is exp_ctrl

    mat = yaml.safe_load((REPO_ROOT / "experiments/configurations/noise_regime_matrix.yaml").read_text(encoding="utf-8"))
    assert set(mat["regimes"].keys()) == {"R_S", "R_P", "R_B"}


def test_evaluation_helpers_and_memory_runner():
    # logical_error_evaluator
    prof = load_code_profile(3)
    syn = {
        "rounds": 2,
        "dX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
    }
    res = evaluate_decoded_episode(prof, syn, [0, 0, 0, 0], np.full(9, 1024, dtype=np.int32))
    assert res["z_ler"] == 0.0 and res["x_ler"] == 0.0

    # mechanism_attribution
    attr = compute_mechanism_attribution(["R_S", "R_P", "R_B"], ["R_S", "R_P", "R_S"])
    assert abs(attr["accuracy"] - (2.0 / 3.0)) < 1e-9

    # adaptation_metrics
    cm = summarize_commit_log([{"committed": True}, {"committed": False}])
    assert cm["n_committed"] == 1 and cm["n_rejected_or_held"] == 1 and cm["n_proposals"] == 2

    # statistical_analysis
    lo, hi = wilson_95(0, 10)
    assert lo == 0.0 and hi > 0.0
    assert holm_bonferroni([0.01, 0.04]) == [0.02, 0.04]

    # run_memory_experiment
    mem = run_memory_experiment(
        distance=3,
        calibration_json="datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json",
        master_seed=9901,
        rounds=2,
        shots=16,
    )
    assert mem["distance"] == 3 and mem["double_counting_verified"] is True

    # ensure symbols referenced cleanly
    assert callable(run_noise_regime_episodes)
    assert callable(run_v4_ablation)


def test_cli_scripts_validate_generate_inspect_reproduce(tmp_path: Path):
    ok, rows = validate_profiles([3, 5])
    assert ok is True and len(rows) == 2

    for script in (
        "scripts/validate_code_profiles.py",
        "scripts/generate_noise_traces.py",
        "scripts/inspect_control_traces.py",
    ):
        proc = subprocess.run(
            [sys.executable, script],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"{script} failed: {proc.stderr}"
        assert len(proc.stdout.strip()) > 0

    # verify_manifest smoke check
    import hashlib, json
    f = tmp_path / "x.json"
    f.write_bytes(b"{}\n")
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"artifacts": {str(f): hashlib.sha256(b"{}\n").hexdigest()}}), encoding="utf-8")
    ok_m, _ = verify_manifest(m)
    assert ok_m is True
