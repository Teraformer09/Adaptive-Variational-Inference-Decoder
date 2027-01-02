"""
Packet v1 Compatibility Wrapper (Layer 1 — WP 3.3).

Strictly delegates to the existing canonical `simulation/stimulus/packet_codec.py`
so v1 remains byte-for-byte identical for d=3 consumers. Rejects d != 3.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from simulation.stimulus.packet_codec import (
    FLAG_EPOCH_MARKER,
    FLAG_OVERFLOW_WARN,
    FLAG_PARITY_ERR,
    FLAG_VALID_PKT,
    SyndromePacket,
    pack_packet_stream,
    pack_packet_u64,
    unpack_packet_stream,
    unpack_packet_u64,
)

PACKET_V1_MAGIC = 0xAAEC0001
PACKET_V1_SIZE_BYTES = 8


def encode_d3_v1_stream(
    s_x_array: Sequence[int],
    s_z_array: Sequence[int],
    *,
    distance: int = 3,
    start_seq_id: int = 0,
    epoch_id: int = 0,
) -> bytes:
    if distance != 3:
        raise ValueError(f"Packet v1 supports d=3 only (got d={distance}); use packet_codec_v2 for d=5")
    for idx, (sx, sz) in enumerate(zip(s_x_array, s_z_array)):
        if not (0 <= int(sx) <= 0xF) or not (0 <= int(sz) <= 0xF):
            raise ValueError(f"Packet v1 syndrome out of 4-bit range at index {idx}: sx={sx}, sz={sz}")
    return pack_packet_stream(s_x_array, s_z_array, start_seq_id=start_seq_id, epoch_id=epoch_id)


def decode_v1_stream(raw_bytes: bytes) -> Tuple[List[SyndromePacket], dict[str, int]]:
    return unpack_packet_stream(raw_bytes)


__all__ = [
    "PACKET_V1_MAGIC",
    "PACKET_V1_SIZE_BYTES",
    "FLAG_VALID_PKT",
    "FLAG_OVERFLOW_WARN",
    "FLAG_PARITY_ERR",
    "FLAG_EPOCH_MARKER",
    "SyndromePacket",
    "pack_packet_u64",
    "unpack_packet_u64",
    "encode_d3_v1_stream",
    "decode_v1_stream",
]
