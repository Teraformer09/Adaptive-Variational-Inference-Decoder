"""V4 Test — Canonical code profile validator (single source of truth across both import paths)."""

from architecture.code_model.code_validator import validate_code_profile as canonical_validate
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.code_model.code_validator import validate_code_profile as legacy_validate


def test_canonical_and_legacy_validators_match_d3_and_d5() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        r1 = canonical_validate(p.code)
        r2 = legacy_validate(p.code)
        assert r1 == r2
        assert r1["all_checks_passed"] is True
        assert r1["distance"] == d
