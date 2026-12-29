"""
CSS Code Profile Validator (Layer 1 Hardware Integration — WP 1.1).

Validates rotated surface-code profiles loaded from JSON or built via
`css_code_builder.py` without inferring distance from filenames or hardcoding
d=3 check counts.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

import numpy as np

from simulation.reference.code_model.css_code_builder import (
    RotatedSurfaceCode,
    gf2_in_rowspace,
    gf2_rank,
)


def compute_profile_hash(payload: Dict[str, Any]) -> str:
    """Compute a canonical SHA-256 hash over a profile dictionary (excluding profile_hash)."""
    canonical = {k: v for k, v in payload.items() if k != "profile_hash"}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_binary_matrix(mat: np.ndarray) -> bool:
    return mat.ndim == 2 and bool(np.all((mat == 0) | (mat == 1)))


def _supports_match_matrix(supports: List[List[int]], matrix: np.ndarray) -> bool:
    if len(supports) != matrix.shape[0]:
        return False
    n = matrix.shape[1]
    for r, supp in enumerate(supports):
        if any(idx < 0 or idx >= n for idx in supp):
            return False
        if len(set(supp)) != len(supp):
            return False
        expected = np.zeros(n, dtype=np.uint8)
        expected[supp] = 1
        if not np.array_equal(expected, matrix[r]):
            return False
    return True


def validate_code_profile(
    code: RotatedSurfaceCode,
    *,
    profile_dict: Dict[str, Any] | None = None,
    verify_stored_hash: bool = True,
) -> Dict[str, Any]:
    """Run strict structural, algebraic, and provenance checks on a CodeProfile."""
    errors: List[str] = []

    if code.distance < 3 or code.distance % 2 == 0:
        errors.append(f"Invalid odd distance d={code.distance}")
    expected_n = code.distance * code.distance
    expected_checks = (expected_n - 1) // 2

    if code.n_data != expected_n:
        errors.append(f"n_data={code.n_data} != d^2={expected_n}")
    if code.n_x_checks != expected_checks or code.n_z_checks != expected_checks:
        errors.append(
            f"check counts ({code.n_x_checks}, {code.n_z_checks}) != expected ({expected_checks}, {expected_checks})"
        )

    hx = np.asarray(code.Hx, dtype=np.uint8)
    hz = np.asarray(code.Hz, dtype=np.uint8)
    lx = np.asarray(code.logical_X, dtype=np.uint8)
    lz = np.asarray(code.logical_Z, dtype=np.uint8)

    if not _is_binary_matrix(hx) or hx.shape != (code.n_x_checks, code.n_data):
        errors.append(f"Hx invalid binary matrix or shape {hx.shape}")
    if not _is_binary_matrix(hz) or hz.shape != (code.n_z_checks, code.n_data):
        errors.append(f"Hz invalid binary matrix or shape {hz.shape}")
    if not _is_binary_matrix(lx) or lx.shape != (code.n_logical, code.n_data):
        errors.append(f"logical_X invalid shape {lx.shape}")
    if not _is_binary_matrix(lz) or lz.shape != (code.n_logical, code.n_data):
        errors.append(f"logical_Z invalid shape {lz.shape}")

    if not _supports_match_matrix(code.x_check_supports, hx):
        errors.append("x_check_supports do not match Hx rows")
    if not _supports_match_matrix(code.z_check_supports, hz):
        errors.append("z_check_supports do not match Hz rows")

    commutes = False
    rank_x = rank_z = k = -1
    lx_comm_hz = lz_comm_hx = lx_lz_anticomm = lx_nontrivial = lz_nontrivial = False
    lx_weight = int(np.sum(lx[0])) if lx.size else 0
    lz_weight = int(np.sum(lz[0])) if lz.size else 0

    if not errors:
        comm = (hx @ hz.T) % 2
        commutes = bool(np.all(comm == 0))
        if not commutes:
            errors.append("Hx @ Hz^T != 0 (mod 2)")

        rank_x = gf2_rank(hx)
        rank_z = gf2_rank(hz)
        k = code.n_data - rank_x - rank_z
        if rank_x != code.n_x_checks:
            errors.append(f"rank(Hx)={rank_x} != n_x_checks={code.n_x_checks}")
        if rank_z != code.n_z_checks:
            errors.append(f"rank(Hz)={rank_z} != n_z_checks={code.n_z_checks}")
        if k != code.n_logical:
            errors.append(f"logical count k={k} != {code.n_logical}")

        lx_comm_hz = bool(np.all((hz @ lx.T) % 2 == 0))
        lz_comm_hx = bool(np.all((hx @ lz.T) % 2 == 0))
        lx_lz_anticomm = bool(
            np.all((lx @ lz.T) % 2 == np.eye(code.n_logical, dtype=np.uint8))
        )
        lx_nontrivial = not gf2_in_rowspace(lx[0], hx)
        lz_nontrivial = not gf2_in_rowspace(lz[0], hz)

        if not lx_comm_hz:
            errors.append("logical_X does not commute with Hz")
        if not lz_comm_hx:
            errors.append("logical_Z does not commute with Hx")
        if not lx_lz_anticomm:
            errors.append("logical_X and logical_Z do not anticommute")
        if not lx_nontrivial:
            errors.append("logical_X lies in rowspace(Hx)")
        if not lz_nontrivial:
            errors.append("logical_Z lies in rowspace(Hz)")
        if lx_weight < code.distance or lz_weight < code.distance:
            errors.append(f"logical weights ({lx_weight}, {lz_weight}) < distance {code.distance}")

    if len(code.data_coords) != code.n_data:
        errors.append("data_coords length mismatch")
    if len(code.x_check_coords) != code.n_x_checks:
        errors.append("x_check_coords length mismatch")
    if len(code.z_check_coords) != code.n_z_checks:
        errors.append("z_check_coords length mismatch")

    hash_ok = True
    computed_hash = ""
    if profile_dict is not None:
        computed_hash = compute_profile_hash(profile_dict)
        if verify_stored_hash:
            stored = profile_dict.get("profile_hash", "")
            hash_ok = stored == computed_hash
            if not hash_ok:
                errors.append(f"profile_hash mismatch: stored={stored} computed={computed_hash}")

    return {
        "code_name": code.name,
        "distance": code.distance,
        "n_data": code.n_data,
        "n_x_checks": code.n_x_checks,
        "n_z_checks": code.n_z_checks,
        "n_logical": k,
        "rank_Hx": rank_x,
        "rank_Hz": rank_z,
        "css_commutes_mod2": commutes,
        "logical_X_commutes_with_Hz": lx_comm_hz,
        "logical_Z_commutes_with_Hx": lz_comm_hx,
        "logical_X_Z_anticommute": lx_lz_anticomm,
        "logical_X_nontrivial": lx_nontrivial,
        "logical_Z_nontrivial": lz_nontrivial,
        "logical_X_weight": lx_weight,
        "logical_Z_weight": lz_weight,
        "profile_hash_verified": hash_ok,
        "profile_hash": computed_hash,
        "errors": errors,
        "all_checks_passed": len(errors) == 0,
    }
