"""Validate canonical d=3 and d=5 code profiles (AVID V4)."""

from architecture.code_model.code_validator import validate_code_profile
from simulation.reference.code_model.code_registry import load_code_profile


def main() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        rep = validate_code_profile(p.code)
        assert rep["all_checks_passed"], rep["errors"]
        print(f"[PASS] d={d} profile_hash={p.profile_hash[:16]}... ranks=({rep['rank_Hx']},{rep['rank_Hz']})")


if __name__ == "__main__":
    main()
