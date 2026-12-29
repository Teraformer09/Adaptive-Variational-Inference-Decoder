"""
Code Profile Registry (Layer 1 Hardware Integration — WP 1.1).

Loads canonical rotated surface-code profiles (d=3 and d=5) from
`architecture/code_model/rotated_surface_d{3,5}.json` — generated directly
from the existing authoritative matrices in `architecture/code_model/{Hx,Hz,logical_operators}.json`
— validates them strictly via `code_validator`, and exposes immutable
`CodeProfile` instances with verified SHA-256 profile hashes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from simulation.reference.code_model.code_validator import (
    compute_profile_hash,
    validate_code_profile,
)
from simulation.reference.code_model.css_code_builder import RotatedSurfaceCode
from simulation.reference.code_model.tanner_graph_builder import (
    TannerGraph,
    build_tanner_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_MODEL_DIR = REPO_ROOT / "architecture" / "code_model"

_PROFILE_FILES: Dict[str, Path] = {
    "rotated_surface_d3": CODE_MODEL_DIR / "rotated_surface_d3.json",
    "rotated_surface_d5": CODE_MODEL_DIR / "rotated_surface_d5.json",
}
_DISTANCE_ALIAS: Dict[int, str] = {
    3: "rotated_surface_d3",
    5: "rotated_surface_d5",
}


@dataclass(frozen=True)
class CodeProfile:
    profile_id: str
    code: RotatedSurfaceCode
    profile_hash: str
    boundary_convention: Dict[str, Any]
    interaction_schedule: Dict[str, Any]
    source_contract: str
    raw_metadata: Dict[str, Any]

    @property
    def distance(self) -> int:
        return self.code.distance

    @property
    def n_data(self) -> int:
        return self.code.n_data

    @property
    def n_x_checks(self) -> int:
        return self.code.n_x_checks

    @property
    def n_z_checks(self) -> int:
        return self.code.n_z_checks

    @property
    def n_checks_per_round(self) -> int:
        return self.code.n_x_checks + self.code.n_z_checks

    def tanner_graph(self, basis: str) -> TannerGraph:
        return build_tanner_graph(self.code, basis)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "code_name": self.code.name,
            "distance": self.distance,
            "n_data": self.n_data,
            "n_x_checks": self.n_x_checks,
            "n_z_checks": self.n_z_checks,
            "n_checks_per_round": self.n_checks_per_round,
            "profile_hash": self.profile_hash,
            "source_contract": self.source_contract,
        }


def _profile_from_json(path: Path, verify_hash: bool = True) -> CodeProfile:
    data = json.loads(path.read_text(encoding="utf-8"))
    code = RotatedSurfaceCode(
        name=str(data["code_name"]),
        distance=int(data["distance"]),
        n_data=int(data["n_data"]),
        n_x_checks=int(data["n_x_checks"]),
        n_z_checks=int(data["n_z_checks"]),
        n_logical=int(data["n_logical"]),
        Hx=np.asarray(data["Hx"], dtype=np.uint8),
        Hz=np.asarray(data["Hz"], dtype=np.uint8),
        logical_X=np.asarray(data["logical_X"], dtype=np.uint8),
        logical_Z=np.asarray(data["logical_Z"], dtype=np.uint8),
        data_coords=[tuple(int(v) for v in pt) for pt in data["data_coords"]],
        x_check_coords=[tuple(float(v) for v in pt) for pt in data["x_check_coords"]],
        z_check_coords=[tuple(float(v) for v in pt) for pt in data["z_check_coords"]],
        x_check_supports=[[int(q) for q in row] for row in data["x_check_supports"]],
        z_check_supports=[[int(q) for q in row] for row in data["z_check_supports"]],
        zz_edges=[(int(a), int(b)) for a, b in data["zz_edges"]],
    )
    report = validate_code_profile(code, profile_dict=data, verify_stored_hash=verify_hash)
    if not report["all_checks_passed"]:
        raise ValueError(f"CodeProfile validation failed for {path.name}: {report['errors']}")

    return CodeProfile(
        profile_id=str(data["profile_id"]),
        code=code,
        profile_hash=str(data.get("profile_hash") or compute_profile_hash(data)),
        boundary_convention=dict(data["boundary_convention"]),
        interaction_schedule=dict(data["interaction_schedule"]),
        source_contract=str(data["source_contract"]),
        raw_metadata={
            "schema_version": data["schema_version"],
            "file_path": str(path.relative_to(REPO_ROOT)),
        },
    )


def list_profiles() -> List[str]:
    return sorted(_PROFILE_FILES.keys())


def load_code_profile(identifier: str | int, *, verify_hash: bool = True) -> CodeProfile:
    """Load and validate a CodeProfile by profile_id ('rotated_surface_d3') or distance (3, 5)."""
    if isinstance(identifier, int):
        if identifier not in _DISTANCE_ALIAS:
            raise KeyError(f"No registered code profile for distance d={identifier}")
        profile_id = _DISTANCE_ALIAS[identifier]
    else:
        profile_id = str(identifier)
        if profile_id not in _PROFILE_FILES:
            raise KeyError(f"Unknown code profile '{profile_id}'; available={list_profiles()}")
    return _profile_from_json(_PROFILE_FILES[profile_id], verify_hash=verify_hash)
