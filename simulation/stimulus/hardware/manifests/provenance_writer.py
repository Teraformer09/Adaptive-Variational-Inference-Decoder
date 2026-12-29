"""Provenance Writer with Secret Redaction (Layer 1 — WP 2.5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

_REDACT_KEYS = ("token", "api_key", "secret", "password", "authorization", "credential")


def redact_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if any(rk in str(k).lower() for rk in _REDACT_KEYS) else redact_secrets(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_secrets(x) for x in obj]
    return obj


def write_manifest_json(path: str | Path, payload: Dict[str, Any]) -> str:
    clean = redact_secrets(payload)
    encoded = (json.dumps(clean, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()
