"""Packet Stream Writer (Layer 1 — WP 3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from simulation.packet.packet_codec_v1 import encode_d3_v1_stream
from simulation.packet.packet_codec_v2 import SyndromePacketV2, encode_stream_v2


def write_v1_stream(path: str | Path, s_x_array: Sequence[int], s_z_array: Sequence[int], *, start_seq_id: int = 0, epoch_id: int = 0) -> bytes:
    data = encode_d3_v1_stream(s_x_array, s_z_array, distance=3, start_seq_id=start_seq_id, epoch_id=epoch_id)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return data


def write_v2_stream(path: str | Path, packets: Sequence[SyndromePacketV2], *, include_header: bool = True) -> bytes:
    data = encode_stream_v2(packets, include_header=include_header)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return data
