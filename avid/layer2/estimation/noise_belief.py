"""Canonical Immutable Structured NoiseBelief Representation (AVID V4.2).

Preserves per-qubit X/Z single-qubit error probabilities, canonical pair-keyed
ZZ/XX/XZ mechanism maps, burst probability, temporal correlation, per-parameter
uncertainty, validity masks, observation timestamp/window, and code-profile hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Set, Tuple

import numpy as np

NOISE_BELIEF_SCHEMA_VERSION = "v4.2.0"


def canonical_pair(u: int, v: int) -> Tuple[int, int]:
    ui, vi = int(u), int(v)
    if ui == vi:
        raise ValueError(f"Self-edge ({ui}, {vi}) is invalid")
    return (ui, vi) if ui < vi else (vi, ui)


def _validate_prob(val: float, name: str, *, lo: float = 0.0, hi: float = 0.5) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if f < lo or f > hi:
        raise ValueError(f"{name} must lie in [{lo}, {hi}], got {f}")
    return f


def _validate_pair_map(
    raw: Mapping[Tuple[int, int], float],
    name: str,
    *,
    n_data: int,
    allowed_pairs: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    for pair, val in raw.items():
        if len(pair) != 2:
            raise ValueError(f"{name} entry {pair!r} must be a 2-tuple")
        cp = canonical_pair(pair[0], pair[1])
        if cp[0] < 0 or cp[1] >= n_data:
            raise ValueError(f"{name} pair {cp} out of bounds for n_data={n_data}")
        if allowed_pairs is not None and cp not in allowed_pairs:
            raise ValueError(f"{name} pair {cp} not present in declared profile connectivity")
        if cp in out:
            raise ValueError(f"Duplicate canonical pair {cp} in {name}")
        out[cp] = _validate_prob(val, f"{name}[{cp}]")
    return dict(sorted(out.items()))


@dataclass(frozen=True)
class NoiseBelief:
    distance: int
    profile_hash: str
    p_x_single: np.ndarray
    p_z_single: np.ndarray
    p_xx_pair: Dict[Tuple[int, int], float]
    p_zz_pair: Dict[Tuple[int, int], float]
    p_xz_pair: Dict[Tuple[int, int], float]
    p_burst: float
    temporal_rho: float
    uncertainty: Dict[str, float]
    round_index: int
    confidence: float
    validity: Dict[str, bool]
    schema_version: str = NOISE_BELIEF_SCHEMA_VERSION
    window_id: str = "default"
    timestamp_s: float = 0.0
    streams_used: Tuple[str, ...] = ("syndrome",)
    identifiable: bool = True

    def __post_init__(self) -> None:
        if self.distance not in (3, 5):
            raise ValueError(f"Unsupported distance {self.distance}; expected 3 or 5")
        expected_n = self.distance * self.distance
        if not isinstance(self.profile_hash, str) or len(self.profile_hash) < 8:
            raise ValueError("profile_hash must be a non-empty hash string")

        px = np.asarray(self.p_x_single, dtype=np.float64).copy()
        pz = np.asarray(self.p_z_single, dtype=np.float64).copy()
        if px.shape != (expected_n,) or pz.shape != (expected_n,):
            raise ValueError(
                f"p_x_single/p_z_single must have shape ({expected_n},), got {px.shape} and {pz.shape}"
            )
        if not np.all(np.isfinite(px)) or not np.all(np.isfinite(pz)):
            raise ValueError("p_x_single/p_z_single must be finite")
        if np.any((px < 0.0) | (px > 0.5)) or np.any((pz < 0.0) | (pz > 0.5)):
            raise ValueError("p_x_single/p_z_single probabilities must lie in [0.0, 0.5]")
        px.setflags(write=False)
        pz.setflags(write=False)
        object.__setattr__(self, "p_x_single", px)
        object.__setattr__(self, "p_z_single", pz)

        object.__setattr__(self, "p_xx_pair", _validate_pair_map(self.p_xx_pair, "p_xx_pair", n_data=expected_n))
        object.__setattr__(self, "p_zz_pair", _validate_pair_map(self.p_zz_pair, "p_zz_pair", n_data=expected_n))
        object.__setattr__(self, "p_xz_pair", _validate_pair_map(self.p_xz_pair, "p_xz_pair", n_data=expected_n))

        object.__setattr__(self, "p_burst", _validate_prob(self.p_burst, "p_burst", lo=0.0, hi=1.0))
        rho = float(self.temporal_rho)
        if not np.isfinite(rho) or not (-1.0 < rho < 1.0):
            raise ValueError(f"temporal_rho must satisfy -1 < rho < 1, got {self.temporal_rho!r}")
        object.__setattr__(self, "temporal_rho", rho)
        object.__setattr__(self, "confidence", _validate_prob(self.confidence, "confidence", lo=0.0, hi=1.0))
        if not np.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError(f"timestamp_s must be finite and >= 0, got {self.timestamp_s!r}")

        unc = {}
        for k, v in self.uncertainty.items():
            fv = float(v)
            if not np.isfinite(fv) or fv < 0.0:
                raise ValueError(f"uncertainty[{k!r}] must be finite and >= 0, got {v!r}")
            unc[str(k)] = fv
        object.__setattr__(self, "uncertainty", unc)
        object.__setattr__(self, "validity", {str(k): bool(v) for k, v in self.validity.items()})
        object.__setattr__(self, "streams_used", tuple(str(s) for s in self.streams_used))

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(include_hash=False), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def validate_against_profile(self, *, distance: int, profile_hash: str, allowed_pairs: Optional[Set[Tuple[int, int]]] = None) -> None:
        if self.distance != distance:
            raise ValueError(f"Belief distance {self.distance} != profile distance {distance}")
        if self.profile_hash != profile_hash:
            raise ValueError(f"Belief profile_hash mismatch: {self.profile_hash} != {profile_hash}")
        if allowed_pairs is not None:
            for name, pmap in (("p_xx_pair", self.p_xx_pair), ("p_zz_pair", self.p_zz_pair), ("p_xz_pair", self.p_xz_pair)):
                bad = [p for p in pmap if p not in allowed_pairs]
                if bad:
                    raise ValueError(f"{name} contains pairs not in profile connectivity: {bad}")

    def to_dict(self, *, include_hash: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "distance": self.distance,
            "profile_hash": self.profile_hash,
            "p_x_single": [float(x) for x in self.p_x_single],
            "p_z_single": [float(x) for x in self.p_z_single],
            "p_xx_pair": {f"{u},{v}": float(p) for (u, v), p in sorted(self.p_xx_pair.items())},
            "p_zz_pair": {f"{u},{v}": float(p) for (u, v), p in sorted(self.p_zz_pair.items())},
            "p_xz_pair": {f"{u},{v}": float(p) for (u, v), p in sorted(self.p_xz_pair.items())},
            "p_burst": float(self.p_burst),
            "temporal_rho": float(self.temporal_rho),
            "uncertainty": dict(sorted(self.uncertainty.items())),
            "round_index": int(self.round_index),
            "confidence": float(self.confidence),
            "validity": dict(sorted(self.validity.items())),
            "window_id": self.window_id,
            "timestamp_s": float(self.timestamp_s),
            "streams_used": list(self.streams_used),
            "identifiable": bool(self.identifiable),
        }
        if include_hash:
            d["content_hash"] = self.content_hash()
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NoiseBelief":
        def _parse_pmap(raw: Mapping[str, Any]) -> Dict[Tuple[int, int], float]:
            out: Dict[Tuple[int, int], float] = {}
            for k, v in raw.items():
                us, vs = str(k).split(",")
                out[canonical_pair(int(us), int(vs))] = float(v)
            return out

        ver = str(data.get("schema_version", ""))
        if ver != NOISE_BELIEF_SCHEMA_VERSION:
            raise ValueError(f"Unsupported NoiseBelief schema_version {ver!r}; expected {NOISE_BELIEF_SCHEMA_VERSION!r}")
        belief = cls(
            distance=int(data["distance"]),
            profile_hash=str(data["profile_hash"]),
            p_x_single=np.asarray(data["p_x_single"], dtype=np.float64),
            p_z_single=np.asarray(data["p_z_single"], dtype=np.float64),
            p_xx_pair=_parse_pmap(data.get("p_xx_pair", {})),
            p_zz_pair=_parse_pmap(data.get("p_zz_pair", {})),
            p_xz_pair=_parse_pmap(data.get("p_xz_pair", {})),
            p_burst=float(data.get("p_burst", 0.0)),
            temporal_rho=float(data.get("temporal_rho", 0.0)),
            uncertainty=dict(data.get("uncertainty", {})),
            round_index=int(data.get("round_index", 0)),
            confidence=float(data.get("confidence", 0.5)),
            validity=dict(data.get("validity", {})),
            schema_version=ver,
            window_id=str(data.get("window_id", "default")),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            streams_used=tuple(data.get("streams_used", ("syndrome",))),
            identifiable=bool(data.get("identifiable", True)),
        )
        if "content_hash" in data and str(data["content_hash"]) != belief.content_hash():
            raise ValueError("NoiseBelief content_hash mismatch during deserialization")
        return belief
