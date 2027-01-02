"""T39 — Unit tests for css_code_builder, code_schema, code_validator & rotated profiles."""

import json
from pathlib import Path

import pytest

from architecture.code_model.code_validator import validate_code_profile, validate_profile_schema
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.code_model.css_code_builder import (
    build_rotated_d3_code,
    build_rotated_d5_code,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_css_code_builder_matches_canonical_json_profiles() -> None:
    c3 = build_rotated_d3_code()
    p3 = load_code_profile("rotated_surface_d3")
    assert c3.Hx.tolist() == p3.code.Hx.tolist()
    assert c3.Hz.tolist() == p3.code.Hz.tolist()
    assert c3.logical_X.tolist() == p3.code.logical_X.tolist()

    c5 = build_rotated_d5_code()
    p5 = load_code_profile("rotated_surface_d5")
    assert c5.Hx.tolist() == p5.code.Hx.tolist()
    assert c5.Hz.tolist() == p5.code.Hz.tolist()


def test_rotated_surface_d3_and_d5_hash_and_tamper_rejected() -> None:
    for fname, builder in (
        ("rotated_surface_d3.json", build_rotated_d3_code),
        ("rotated_surface_d5.json", build_rotated_d5_code),
    ):
        raw = json.loads((REPO_ROOT / "architecture/code_model" / fname).read_text())
        assert validate_profile_schema(raw) == []
        tampered = dict(raw, profile_hash="a" * 64)
        rep = validate_code_profile(builder(), profile_dict=tampered, verify_stored_hash=True)
        assert rep["all_checks_passed"] is False

    with pytest.raises(KeyError):
        load_code_profile("rotated_surface_d9")
