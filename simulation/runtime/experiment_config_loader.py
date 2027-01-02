"""YAML Experiment Configuration Loader with Schema & Bounds Validation (AVID V4)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Set

import yaml

SUPPORTED_SCHEMA_VERSIONS: Set[str] = {"1.0.0"}


@dataclass(frozen=True)
class LoadedConfig:
    """Immutable validated configuration snapshot with provenance hash."""

    path: str
    schema_version: str
    content_sha256: str
    data: Mapping[str, Any]


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _compute_canonical_hash(data: Mapping[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML mapping (raises ValueError on non-mapping or missing file)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    return data


def validate_config_mapping(
    data: Mapping[str, Any],
    *,
    required_keys: Iterable[str] = (),
    supported_versions: Set[str] = SUPPORTED_SCHEMA_VERSIONS,
) -> None:
    """Validate schema_version, required keys, and key cross-field constraints."""
    if not isinstance(data, Mapping):
        raise ValueError("Configuration must be a mapping")

    if "schema_version" in data:
        ver = str(data["schema_version"])
        if ver not in supported_versions:
            raise ValueError(
                f"Unsupported schema_version {ver!r}; supported={sorted(supported_versions)}"
            )
    elif required_keys and "schema_version" in required_keys:
        raise ValueError("Missing required field 'schema_version'")

    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Cross-field domain checks shared across V4 default/experiment configs.
    if data.get("ibm_runtime_enabled") is True and data.get("simulation_only") is True:
        raise ValueError("Contradictory config: simulation_only=true and ibm_runtime_enabled=true")
    if "ar1_rho" in data:
        rho = float(data["ar1_rho"])
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"ar1_rho must satisfy -1 < rho < 1, got {rho}")
    for pkey in ("single_qubit_base_p", "readout_flip_base_p", "reset_flip_base_p"):
        if pkey in data:
            val = float(data[pkey])
            if not (0.0 <= val <= 0.5):
                raise ValueError(f"{pkey} must satisfy 0 <= p <= 0.5, got {val}")
    if "llr_clip_min" in data and "llr_clip_max" in data:
        if int(data["llr_clip_min"]) >= int(data["llr_clip_max"]):
            raise ValueError("llr_clip_min must be strictly less than llr_clip_max")
    if "default_distance" in data and "allowed_distances" in data:
        if data["default_distance"] not in data["allowed_distances"]:
            raise ValueError(
                f"default_distance={data['default_distance']} not in allowed_distances={data['allowed_distances']}"
            )
    if "default_rounds" in data and int(data["default_rounds"]) < 1:
        raise ValueError(f"default_rounds must be >= 1, got {data['default_rounds']}")
    if "default_shots" in data and int(data["default_shots"]) < 1:
        raise ValueError(f"default_shots must be >= 1, got {data['default_shots']}")
    if "default_timesteps" in data and int(data["default_timesteps"]) < 1:
        raise ValueError(f"default_timesteps must be >= 1, got {data['default_timesteps']}")


def load_validated_config(
    path: str | Path,
    *,
    required_keys: Iterable[str] = ("schema_version",),
    supported_versions: Set[str] = SUPPORTED_SCHEMA_VERSIONS,
    overrides: Optional[Mapping[str, Any]] = None,
) -> LoadedConfig:
    """Load, optionally merge overrides, validate, freeze, and hash a YAML config."""
    p = Path(path)
    raw = load_yaml_config(p)
    merged: Dict[str, Any] = dict(raw)
    if overrides:
        merged.update(overrides)
    validate_config_mapping(merged, required_keys=required_keys, supported_versions=supported_versions)
    content_hash = _compute_canonical_hash(merged)
    return LoadedConfig(
        path=str(p),
        schema_version=str(merged.get("schema_version", "unknown")),
        content_sha256=content_hash,
        data=_freeze(merged),
    )
