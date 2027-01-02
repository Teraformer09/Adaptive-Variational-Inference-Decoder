"""Packet Stream Reader (Layer 1 — WP 3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from simulation.packet.packet_codec_v1 import SyndromePacket, decode_v1_stream
from simulation.packet.packet_codec_v2 import SyndromePacketV2, decode_stream_v2


def read_v1_stream(path: str | Path) -> Tuple[List[SyndromePacket], Dict[str, int]]:
    return decode_v1_stream(Path(path).read_bytes())


def read_v2_stream(path: str | Path, *, has_header: bool = True) -> Tuple[List[SyndromePacketV2], Dict[str, int]]:
    return decode_stream_v2(Path(path).read_bytes(), has_header=has_header)
