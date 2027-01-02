"""
Canonical Code Profile Validator Compatibility Entry Point (AVID V4).

Delegates directly to `simulation.reference.code_model.code_validator` so there
is a single source of truth for GF(2) rank, CSS commutation, logical operator
anticommutation, and SHA-256 profile-hash verification.
"""

from __future__ import annotations

from simulation.reference.code_model.code_validator import (
    compute_profile_hash,
    validate_code_profile,
)

__all__ = ["compute_profile_hash", "validate_code_profile"]
