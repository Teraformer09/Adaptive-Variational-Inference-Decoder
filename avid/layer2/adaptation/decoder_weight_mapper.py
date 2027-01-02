"""Decoder Weight Mapper: legacy Q7.8 + V4.2 mechanism-aware structured projection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.noise_belief import NoiseBelief

WEIGHT_BANK_SCHEMA_VERSION = "v4.2.0"


def prob_to_q7_8_llr(p: float, *, clip_min: int = -32768, clip_max: int = 32767) -> int:
    pc = float(np.clip(p, 1.0e-5, 1.0 - 1.0e-5))
    llr = float(np.log((1.0 - pc) / pc))
    return int(np.clip(round(llr * 256.0), clip_min, clip_max))


def probs_to_q7_8_vector(probs: np.ndarray) -> np.ndarray:
    return np.array([prob_to_q7_8_llr(float(p)) for p in probs], dtype=np.int32)


def _prob_to_float_llr(p: float, eps: float = 1.0e-5) -> float:
    pc = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log((1.0 - pc) / pc))


@dataclass(frozen=True)
class StructuredDecoderWeights:
    schema_version: str
    decoder_mode: str                   # "standard_bp" | "marginal_bp" | "correlated_bp"
    mapping_fidelity: str               # "exact" | "marginalised"
    distance: int
    profile_hash: str
    registry_hash: str
    x_probs: np.ndarray                 # shape (n_data,), X-error probabilities (detected by Z checks)
    z_probs: np.ndarray                 # shape (n_data,), Z-error probabilities (detected by X checks)
    x_llr_float: np.ndarray             # shape (n_data,)
    z_llr_float: np.ndarray             # shape (n_data,)
    x_llr_q7_8: np.ndarray              # shape (n_data,), int32
    z_llr_q7_8: np.ndarray              # shape (n_data,), int32
    pair_xx_probs: Dict[Tuple[int, int], float]
    pair_zz_probs: Dict[Tuple[int, int], float]
    pair_xz_probs: Dict[Tuple[int, int], float]
    quantization_max_abs_err: float
    saturated_count: int
    checksum: str


def belief_to_decoder_weights(
    belief: NoiseBelief,
    registry: PairEdgeRegistry,
    *,
    decoder_mode: str = "correlated_bp",
    clip_min: int = -32768,
    clip_max: int = 32767,
) -> StructuredDecoderWeights:
    if decoder_mode not in ("standard_bp", "marginal_bp", "correlated_bp"):
        raise ValueError(f"Unsupported decoder_mode {decoder_mode!r}")
    allowed = set(registry.pairs)
    belief.validate_against_profile(
        distance=registry.distance,
        profile_hash=registry.profile_hash,
        allowed_pairs=allowed,
    )

    x_probs = np.clip(np.asarray(belief.p_x_single, dtype=np.float64), 1.0e-5, 0.5 - 1.0e-7).copy()
    z_probs = np.clip(np.asarray(belief.p_z_single, dtype=np.float64), 1.0e-5, 0.5 - 1.0e-7).copy()

    # Keep correlated pair probabilities intact in correlated_bp; marginalise ONLY in marginal_bp
    # (never indiscriminately add pair rates to every qubit!).
    if decoder_mode == "marginal_bp":
        mapping_fidelity = "marginalised"
        for (u, v), pp in belief.p_xx_pair.items():
            x_probs[u] = float(np.clip(x_probs[u] + pp - 2.0 * x_probs[u] * pp, 1.0e-5, 0.49))
            x_probs[v] = float(np.clip(x_probs[v] + pp - 2.0 * x_probs[v] * pp, 1.0e-5, 0.49))
        for (u, v), pp in belief.p_zz_pair.items():
            z_probs[u] = float(np.clip(z_probs[u] + pp - 2.0 * z_probs[u] * pp, 1.0e-5, 0.49))
            z_probs[v] = float(np.clip(z_probs[v] + pp - 2.0 * z_probs[v] * pp, 1.0e-5, 0.49))
        for (u, v), pp in belief.p_xz_pair.items():
            # X on u, Z on v
            x_probs[u] = float(np.clip(x_probs[u] + pp - 2.0 * x_probs[u] * pp, 1.0e-5, 0.49))
            z_probs[v] = float(np.clip(z_probs[v] + pp - 2.0 * z_probs[v] * pp, 1.0e-5, 0.49))
        pair_xx: Dict[Tuple[int, int], float] = {}
        pair_zz: Dict[Tuple[int, int], float] = {}
        pair_xz: Dict[Tuple[int, int], float] = {}
    elif decoder_mode == "standard_bp":
        mapping_fidelity = "marginalised"
        pair_xx = {}
        pair_zz = {}
        pair_xz = {}
    else:
        mapping_fidelity = "exact"
        pair_xx = dict(sorted(belief.p_xx_pair.items()))
        pair_zz = dict(sorted(belief.p_zz_pair.items()))
        pair_xz = dict(sorted(belief.p_xz_pair.items()))

    x_llr_f = np.array([_prob_to_float_llr(float(p)) for p in x_probs], dtype=np.float64)
    z_llr_f = np.array([_prob_to_float_llr(float(p)) for p in z_probs], dtype=np.float64)

    x_raw_q = np.rint(x_llr_f * 256.0)
    z_raw_q = np.rint(z_llr_f * 256.0)
    sat_x = int(np.sum((x_raw_q < clip_min) | (x_raw_q > clip_max)))
    sat_z = int(np.sum((z_raw_q < clip_min) | (z_raw_q > clip_max)))
    x_q = np.clip(x_raw_q, clip_min, clip_max).astype(np.int32)
    z_q = np.clip(z_raw_q, clip_min, clip_max).astype(np.int32)

    q_err = max(
        float(np.max(np.abs(x_q / 256.0 - x_llr_f))),
        float(np.max(np.abs(z_q / 256.0 - z_llr_f))),
    )

    payload = json.dumps(
        {
            "schema_version": WEIGHT_BANK_SCHEMA_VERSION,
            "decoder_mode": decoder_mode,
            "profile_hash": registry.profile_hash,
            "registry_hash": registry.registry_hash,
            "x_q": x_q.tolist(),
            "z_q": z_q.tolist(),
            "pair_xx": {f"{u},{v}": float(p) for (u, v), p in pair_xx.items()},
            "pair_zz": {f"{u},{v}": float(p) for (u, v), p in pair_zz.items()},
            "pair_xz": {f"{u},{v}": float(p) for (u, v), p in pair_xz.items()},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    checksum = hashlib.sha256(payload).hexdigest()

    return StructuredDecoderWeights(
        schema_version=WEIGHT_BANK_SCHEMA_VERSION,
        decoder_mode=decoder_mode,
        mapping_fidelity=mapping_fidelity,
        distance=registry.distance,
        profile_hash=registry.profile_hash,
        registry_hash=registry.registry_hash,
        x_probs=x_probs,
        z_probs=z_probs,
        x_llr_float=x_llr_f,
        z_llr_float=z_llr_f,
        x_llr_q7_8=x_q,
        z_llr_q7_8=z_q,
        pair_xx_probs=pair_xx,
        pair_zz_probs=pair_zz,
        pair_xz_probs=pair_xz,
        quantization_max_abs_err=q_err,
        saturated_count=sat_x + sat_z,
        checksum=checksum,
    )
