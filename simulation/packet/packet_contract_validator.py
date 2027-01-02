"""Packet Contract Validator (Layer 1 — WP 3.3 / Gate G6)."""

from __future__ import annotations

from typing import Dict

from simulation.packet.packet_codec_v1 import decode_v1_stream
from simulation.packet.packet_codec_v2 import decode_stream_v2


def validate_packet_bytes(raw: bytes, *, version: int = 2, has_header: bool = True) -> Dict[str, object]:
    try:
        if version == 1:
            pkts, stats = decode_v1_stream(raw)
            return {"is_valid": len(pkts) > 0 and stats["seq_gaps"] == 0, "version": 1, "stats": stats, "error": ""}
        if version == 2:
            pkts, stats = decode_stream_v2(raw, has_header=has_header)
            return {"is_valid": len(pkts) > 0, "version": 2, "stats": stats, "error": ""}
        return {"is_valid": False, "version": version, "stats": {}, "error": f"Unsupported packet version {version}"}
    except Exception as exc:
        return {"is_valid": False, "version": version, "stats": {}, "error": str(exc)}
