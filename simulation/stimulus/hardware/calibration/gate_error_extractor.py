"""Gate Error Extractor (Layer 1 — WP 1.2)."""

from __future__ import annotations

from typing import Any, Optional


def extract_gate_error(raw_gate: Dict[str, Any]) -> Optional[float]:
    val = raw_gate.get("error_rate")
    if val is None:
        val = raw_gate.get("gate_error")
    return float(val) if val is not None else None
