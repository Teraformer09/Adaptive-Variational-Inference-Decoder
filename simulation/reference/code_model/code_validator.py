"""Compatibility wrapper delegating to canonical `architecture.code_model.code_validator`."""

from __future__ import annotations

from architecture.code_model.code_validator import (
    compute_profile_hash,
    find_min_logical_distance_exact,
    gf2_in_rowspace,
    gf2_rank,
    offending_commutation_pairs,
    validate_code_profile,
    validate_profile_schema,
)

__all__ = [
    "compute_profile_hash",
    "find_min_logical_distance_exact",
    "gf2_in_rowspace",
    "gf2_rank",
    "offending_commutation_pairs",
    "validate_code_profile",
    "validate_profile_schema",
]
