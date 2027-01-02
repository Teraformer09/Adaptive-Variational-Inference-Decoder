"""
Canonical Mathematical CSS Code Profile Validator (AVID V4 — Single Source of Truth).

Performs exact GF(2) XOR elimination (never floating-point rank), detects
offending CSS check commutation pairs, validates JSON Schema via `jsonschema`,
checks logical operator commutation/anticommutation/non-triviality, and verifies
minimum code distance via fast bitmask exhaustive search (supporting both d=3
and d=5!).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jsonschema
import numpy as np

CODE_SCHEMA_PATH = Path(__file__).resolve().parent / "code_schema.json"


def gf2_rank(matrix: np.ndarray) -> int:
    """Exact rank over GF(2) using XOR row elimination."""
    a = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    if a.ndim != 2:
        raise ValueError(f"Expected 2D binary matrix, got shape {a.shape}")
    rows, cols = a.shape
    pivot_row = 0
    for col in range(cols):
        candidates = np.flatnonzero(a[pivot_row:, col])
        if not candidates.size:
            continue
        pivot = pivot_row + int(candidates[0])
        if pivot != pivot_row:
            a[[pivot_row, pivot]] = a[[pivot, pivot_row]]
        for r in range(rows):
            if r != pivot_row and a[r, col]:
                a[r] ^= a[pivot_row]
        pivot_row += 1
        if pivot_row == rows:
            break
    return pivot_row


def gf2_in_rowspace(vec: np.ndarray, basis: np.ndarray) -> bool:
    v = np.asarray(vec, dtype=np.uint8).reshape(1, -1) & 1
    b = np.asarray(basis, dtype=np.uint8) & 1
    r0 = gf2_rank(b)
    return gf2_rank(np.vstack([b, v])) == r0


def _rows_to_int_masks(matrix: np.ndarray) -> List[int]:
    m = np.asarray(matrix, dtype=np.uint8) & 1
    masks: List[int] = []
    for row in m:
        val = 0
        for idx, bit in enumerate(row):
            if bit:
                val |= 1 << int(idx)
        masks.append(val)
    return masks


def _int_row_basis(masks: List[int]) -> List[int]:
    """Row-reduced GF(2) basis represented as Python big integers (ultra-fast membership)."""
    basis: List[int] = []
    for m in masks:
        x = m
        for b in basis:
            lsb = b & -b
            if x & lsb:
                x ^= b
        if x:
            # Keep basis ordered cleanly
            basis.append(x)
            basis.sort(key=lambda z: (z & -z))
    return basis


def _in_int_rowspace(vec_mask: int, basis: List[int]) -> bool:
    x = vec_mask
    for b in basis:
        lsb = b & -b
        if x & lsb:
            x ^= b
    return x == 0


def find_min_logical_distance_exact(
    H_check: np.ndarray,
    H_stab: np.ndarray,
    *,
    max_weight: int = 5,
) -> Dict[str, Any]:
    """
    Exact bitmask search over Pauli supports of weight 1..max_weight for a
    non-trivial vector in ker(H_check) \\ rowspace(H_stab).
    Returns exact distance + witness qubit indices if found within max_weight.
    """
    hc = np.asarray(H_check, dtype=np.uint8) & 1
    hs = np.asarray(H_stab, dtype=np.uint8) & 1
    n = hc.shape[1]
    col_syns = [0] * n
    for q in range(n):
        syn = 0
        for r in range(hc.shape[0]):
            if hc[r, q]:
                syn |= 1 << r
        col_syns[q] = syn
    stab_basis = _int_row_basis(_rows_to_int_masks(hs))

    for w in range(1, min(max_weight, n) + 1):
        for cols in itertools.combinations(range(n), w):
            syn = 0
            for q in cols:
                syn ^= col_syns[q]
            if syn == 0:
                vmask = 0
                for q in cols:
                    vmask |= 1 << q
                if not _in_int_rowspace(vmask, stab_basis):
                    return {"distance": w, "witness_support": list(cols), "exact_exhaustive": True}
    return {"distance": None, "witness_support": [], "exact_exhaustive": False}


def offending_commutation_pairs(hx: np.ndarray, hz: np.ndarray) -> List[Tuple[int, int]]:
    comm = (np.asarray(hx, dtype=np.uint8) @ np.asarray(hz, dtype=np.uint8).T) & 1
    return [(int(r), int(c)) for r, c in np.argwhere(comm != 0)]


def compute_profile_hash(payload: Dict[str, Any]) -> str:
    canonical = {k: v for k, v in payload.items() if k != "profile_hash"}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_profile_schema(profile_dict: Dict[str, Any]) -> List[str]:
    schema = json.loads(CODE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [err.message for err in validator.iter_errors(profile_dict)]


def _is_binary_matrix(mat: np.ndarray) -> bool:
    return mat.ndim == 2 and bool(np.all((mat == 0) | (mat == 1)))


def _supports_match_matrix(supports: List[List[int]], matrix: np.ndarray) -> bool:
    if len(supports) != matrix.shape[0]:
        return False
    n = matrix.shape[1]
    seen = set()
    for r, supp in enumerate(supports):
        if any(idx < 0 or idx >= n for idx in supp):
            return False
        key = tuple(sorted(supp))
        if len(key) != len(supp) or key in seen:
            return False
        seen.add(key)
        expected = np.zeros(n, dtype=np.uint8)
        expected[supp] = 1
        if not np.array_equal(expected, matrix[r]):
            return False
    return True


def validate_code_profile(
    code: Any,
    *,
    profile_dict: Dict[str, Any] | None = None,
    verify_stored_hash: bool = True,
    verify_distance: bool = False,
) -> Dict[str, Any]:
    """Run strict schema, algebraic GF(2), logical, distance, and hash checks."""
    errors: List[str] = []
    schema_errors: List[str] = []

    if profile_dict is not None:
        schema_errors = validate_profile_schema(profile_dict)
        errors.extend(f"schema: {e}" for e in schema_errors)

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
        errors.append("x_check_supports do not match Hx rows or contain duplicates")
    if not _supports_match_matrix(code.z_check_supports, hz):
        errors.append("z_check_supports do not match Hz rows or contain duplicates")

    offending: List[Tuple[int, int]] = []
    commutes = False
    rank_x = rank_z = k = -1
    lx_comm_hz = lz_comm_hx = lx_lz_anticomm = lx_nontrivial = lz_nontrivial = False
    lx_weight = int(np.sum(lx[0])) if lx.size else 0
    lz_weight = int(np.sum(lz[0])) if lz.size else 0
    dist_evidence: Dict[str, Any] = {}

    if not errors:
        offending = offending_commutation_pairs(hx, hz)
        commutes = len(offending) == 0
        if not commutes:
            errors.append(f"Hx @ Hz^T != 0 (mod 2) at pairs {offending}")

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

        if verify_distance:
            dx_ev = find_min_logical_distance_exact(hz, hx, max_weight=code.distance)
            dz_ev = find_min_logical_distance_exact(hx, hz, max_weight=code.distance)
            dist_evidence = {"d_X": dx_ev, "d_Z": dz_ev}
            if dx_ev["distance"] != code.distance or dz_ev["distance"] != code.distance:
                errors.append(f"Exact distance mismatch: {dist_evidence}")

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
        "offending_commutation_pairs": offending,
        "logical_X_commutes_with_Hz": lx_comm_hz,
        "logical_Z_commutes_with_Hx": lz_comm_hx,
        "logical_X_Z_anticommute": lx_lz_anticomm,
        "logical_X_nontrivial": lx_nontrivial,
        "logical_Z_nontrivial": lz_nontrivial,
        "logical_X_weight": lx_weight,
        "logical_Z_weight": lz_weight,
        "distance_evidence": dist_evidence,
        "profile_hash_verified": hash_ok,
        "profile_hash": computed_hash,
        "schema_errors": schema_errors,
        "errors": errors,
        "all_checks_passed": len(errors) == 0,
    }
