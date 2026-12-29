"""WP 3.3 / Gate G6 — Candidate Packet v2 128-Bit Codec & Negative Validation Tests."""

from __future__ import annotations

import pytest

from simulation.packet.packet_codec_v2 import (
    FLAG_V2_DROPOUT,
    FLAG_V2_VALID,
    SyndromePacketV2,
    decode_stream_v2,
    encode_stream_v2,
    pack_packet_v2,
    unpack_packet_v2,
)
from simulation.packet.packet_contract_validator import validate_packet_bytes


def test_packet_v2_d3_and_d5_full_24bit_roundtrip() -> None:
    p_d3 = [
        SyndromePacketV2(s_x=0b1010, s_z=0b0101, distance=3, n_check_x=4, n_check_z=4, seq_id=10, epoch_id=1),
        SyndromePacketV2(s_x=0, s_z=0, distance=3, n_check_x=4, n_check_z=4, seq_id=11, epoch_id=1, flags=FLAG_V2_DROPOUT),
    ]
    raw3 = encode_stream_v2(p_d3, include_header=True)
    assert len(raw3) == 16 + 2 * 16
    got3, st3 = decode_stream_v2(raw3, has_header=True)
    assert got3 == p_d3
    assert st3["dropout_packets"] == 1
    assert st3["distance"] == 3

    # d=5 exercises all 12+12 = 24 syndrome bits per round
    p_d5 = [
        SyndromePacketV2(s_x=0xAAA, s_z=0x555, distance=5, n_check_x=12, n_check_z=12, seq_id=0, epoch_id=2),
        SyndromePacketV2(s_x=0xFFF, s_z=0x801, distance=5, n_check_x=12, n_check_z=12, seq_id=1, epoch_id=3),
    ]
    raw5 = encode_stream_v2(p_d5, include_header=True)
    assert len(raw5) == 16 + 2 * 16
    got5, st5 = decode_stream_v2(raw5, has_header=True)
    assert got5 == p_d5
    assert st5["n_check_x"] == 12 and st5["n_check_z"] == 12


def test_packet_v2_rejects_malformed_reserved_parity_gaps_and_regressions() -> None:
    # Oversized syndrome for declared width
    with pytest.raises(ValueError, match="exceeds 4-bit width"):
        pack_packet_v2(SyndromePacketV2(s_x=16, s_z=0, distance=3, n_check_x=4, n_check_z=4, seq_id=0))

    # Reserved flag bits
    with pytest.raises(ValueError, match="reserved bits"):
        pack_packet_v2(SyndromePacketV2(s_x=0, s_z=0, distance=3, n_check_x=4, n_check_z=4, seq_id=0, flags=FLAG_V2_VALID | 0x80))

    # Bit-flip parity error caught on unpack
    raw = bytearray(pack_packet_v2(SyndromePacketV2(s_x=3, s_z=5, distance=3, n_check_x=4, n_check_z=4, seq_id=7)))
    raw[0] ^= 0x01
    with pytest.raises(ValueError, match="parity mismatch"):
        unpack_packet_v2(bytes(raw))

    # Sequence gap rejected
    gap = encode_stream_v2([
        SyndromePacketV2(s_x=0, s_z=0, distance=5, n_check_x=12, n_check_z=12, seq_id=0, epoch_id=0),
        SyndromePacketV2(s_x=0, s_z=0, distance=5, n_check_x=12, n_check_z=12, seq_id=2, epoch_id=0),
    ])
    assert not validate_packet_bytes(gap, version=2)["is_valid"]

    # Epoch regression rejected
    reg = encode_stream_v2([
        SyndromePacketV2(s_x=0, s_z=0, distance=5, n_check_x=12, n_check_z=12, seq_id=0, epoch_id=5),
        SyndromePacketV2(s_x=0, s_z=0, distance=5, n_check_x=12, n_check_z=12, seq_id=1, epoch_id=4),
    ])
    assert not validate_packet_bytes(reg, version=2)["is_valid"]

    # Truncated length rejected
    assert not validate_packet_bytes(gap[:-3], version=2)["is_valid"]
