"""T5 — Code parameters, JSON schema validation & rejection of inconsistent profiles."""

import json
from pathlib import Path

from architecture.code_model.code_validator import validate_code_profile, validate_profile_schema
from simulation.reference.code_model.code_registry import load_code_profile

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_code_parameters_and_schema_d3_d5() -> None:
    for d, fname in ((3, "rotated_surface_d3.json"), (5, "rotated_surface_d5.json")):
        raw = json.loads((REPO_ROOT / "architecture/code_model" / fname).read_text())
        assert validate_profile_schema(raw) == []
        p = load_code_profile(d)
        rep = validate_code_profile(p.code, profile_dict=raw, verify_stored_hash=True, verify_distance=False)
        assert rep["all_checks_passed"], rep["errors"]
        assert rep["n_data"] == d * d
        assert rep["n_x_checks"] == (d * d - 1) // 2
        assert rep["n_z_checks"] == (d * d - 1) // 2
        assert rep["n_logical"] == 1


def test_schema_rejects_bad_version_and_duplicate_support() -> None:
    raw = json.loads((REPO_ROOT / "architecture/code_model/rotated_surface_d3.json").read_text())
    bad_ver = dict(raw, schema_version="9.9.9")
    assert len(validate_profile_schema(bad_ver)) > 0

    dup = json.loads(json.dumps(raw))
    dup["x_check_supports"][0] = [0, 0]
    assert len(validate_profile_schema(dup)) > 0
