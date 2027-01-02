"""WP 3.3 / Gate G6 — Packet v1 Byte-for-Byte Compatibility & d=5 Refusal Tests."""

from __future__ import annotations

import struct

import pytest

from simulation.packet.packet_codec_v1 import (
    FLAG_VALID_PKT,
    decode_v1_stream,
    encode_d3_v1_stream,
    pack_packet_u64,
)
from simulation.stimulus.packet_codec import pack_packet_stream


def test_packet_v1_golden_vector_and_byte_parity() -> None:
    sx = [0, 5, 10, 15]
    sz = [1, 6, 9, 14]
    ref_bytes = pack_packet_stream(sx, sz, start_seq_id=100, epoch_id=7)
    wrap_bytes = encode_d3_v1_stream(sx, sz, distance=3, start_seq_id=100, epoch_id=7)
    assert wrap_bytes == ref_bytes
    assert len(wrap_bytes) == 32  # 4 rounds * 8 bytes

    # Verify canonical word bit layout independently via struct
    (w1,) = struct.unpack_from("<Q", wrap_bytes, 8)
    assert w1 == pack_packet_u64(5, 6, 101, epoch_id=7, flags=FLAG_VALID_PKT)
    assert (w1 & 0xF) == 5
    assert ((w1 >> 4) & 0xF) == 6
    assert ((w1 >> 8) & 0xFF) == FLAG_VALID_PKT
    assert ((w1 >> 16) & 0xFFFF) == 7
    assert ((w1 >> 32) & 0xFFFFFFFF) == 101

    pkts, stats = decode_v1_stream(wrap_bytes)
    assert stats == {"total_packets": 4, "seq_gaps": 0, "invalid_packets": 0}
    assert [p.s_x for p in pkts] == sx
    assert [p.s_z for p in pkts] == sz


def test_packet_v1_rejects_d5_and_overflow_syndrome() -> None:
    with pytest.raises(ValueError, match="d=3 only"):
        encode_d3_v1_stream([0], [0], distance=5)
    with pytest.raises(ValueError, match="4-bit range"):
        encode_d3_v1_stream([16], [0], distance=3)
