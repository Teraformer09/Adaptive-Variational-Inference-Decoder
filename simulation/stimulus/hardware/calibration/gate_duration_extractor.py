"""Gate Duration Extractor (Layer 1 — WP 1.2)."""

from __future__ import annotations

from typing import Any, Optional

_UNIT_SCALE = {"s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def extract_gate_duration_s(raw_gate: Dict[str, Any]) -> Optional[float]:
    val = raw_gate.get("duration_s")
    if val is not None:
        return float(val)
    raw_dur = raw_gate.get("duration")
    if raw_dur is None:
        return None
    unit = str(raw_gate.get("duration_unit", "s")).lower()
    if unit not in _UNIT_SCALE:
        raise ValueError(f"Unsupported duration unit '{unit}'")
    return float(raw_dur) * _UNIT_SCALE[unit]
