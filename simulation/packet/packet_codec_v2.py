"""
Generalized 128-Bit Syndrome Packet Codec v2 (Layer 1 — WP 3.3).

Supports rotated d=3 (4+4 checks) and d=5 (12+12 = 24 checks/round) with
explicit distance, check counts, reserved-bit guards, dropout flag, and even
XOR parity. Status: candidate contract pending RTL/firmware review.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Dict, List, Sequence, Tuple

PACKET_V2_MAGIC = 0xAAEC0002
PACKET_V2_VERSION = 2
PACKET_V2_HEADER_BYTES = 16
PACKET_V2_SIZE_BYTES = 16

FLAG_V2_VALID = 1 << 0
FLAG_V2_OVERFLOW = 1 << 1
FLAG_V2_PARITY_ERR = 1 << 2
FLAG_V2_EPOCH_MARK = 1 << 3
FLAG_V2_DROPOUT = 1 << 4
FLAG_V2_RESERVED_MASK = 0xE0

_HEADER_FMT = "<IIIBBBB"
_WORD_FMT = "<QQ"


@dataclass(frozen=True)
class SyndromePacketV2:
    s_x: int
    s_z: int
    distance: int
    n_check_x: int
    n_check_z: int
    seq_id: int
    epoch_id: int = 0
    flags: int = FLAG_V2_VALID
    schema_version: int = PACKET_V2_VERSION

    @property
    def is_valid(self) -> bool:
        return bool(self.flags & FLAG_V2_VALID) and not bool(self.flags & FLAG_V2_PARITY_ERR)


def _even_parity_bit(lo: int, hi_no_parity: int) -> int:
    return (bin(lo & 0xFFFFFFFFFFFFFFFF).count("1") + bin(hi_no_parity & 0x7FFFFFFFFFFFFFFF).count("1")) & 1


def _validate_fields(pkt: SyndromePacketV2) -> None:
    if pkt.schema_version != PACKET_V2_VERSION:
        raise ValueError(f"Unsupported schema_version {pkt.schema_version}; expected {PACKET_V2_VERSION}")
    if pkt.distance not in (3, 5):
        raise ValueError(f"Unsupported code distance d={pkt.distance}; expected 3 or 5")
    if not (1 <= pkt.n_check_x <= 16) or not (1 <= pkt.n_check_z <= 16):
        raise ValueError(f"Check counts out of range: ({pkt.n_check_x}, {pkt.n_check_z})")
    if pkt.s_x < 0 or pkt.s_x >= (1 << pkt.n_check_x):
        raise ValueError(f"s_x={pkt.s_x} exceeds {pkt.n_check_x}-bit width")
    if pkt.s_z < 0 or pkt.s_z >= (1 << pkt.n_check_z):
        raise ValueError(f"s_z={pkt.s_z} exceeds {pkt.n_check_z}-bit width")
    if pkt.flags < 0 or pkt.flags > 0xFF or (pkt.flags & FLAG_V2_RESERVED_MASK):
        raise ValueError(f"Invalid flags byte 0x{pkt.flags:02x} (reserved bits must be 0)")
    if not (0 <= pkt.epoch_id <= 0xFFFF):
        raise ValueError(f"epoch_id out of 16-bit range: {pkt.epoch_id}")
    if not (0 <= pkt.seq_id <= 0xFFFFFFFF):
        raise ValueError(f"seq_id out of 32-bit range: {pkt.seq_id}")


def pack_packet_v2(pkt: SyndromePacketV2) -> bytes:
    _validate_fields(pkt)
    lo = (
        (pkt.s_x & 0xFFFF)
        | ((pkt.s_z & 0xFFFF) << 16)
        | ((pkt.distance & 0xFF) << 32)
        | ((pkt.n_check_x & 0xFF) << 40)
        | ((pkt.n_check_z & 0xFF) << 48)
        | ((pkt.flags & 0xFF) << 56)
    )
    hi_no_p = (
        (pkt.epoch_id & 0xFFFF)
        | ((pkt.seq_id & 0xFFFFFFFF) << 16)
        | ((PACKET_V2_VERSION & 0xFF) << 48)
    )
    par = _even_parity_bit(lo, hi_no_p)
    hi = hi_no_p | (par << 63)
    return struct.pack(_WORD_FMT, lo, hi)


def unpack_packet_v2(raw: bytes) -> SyndromePacketV2:
    if len(raw) != PACKET_V2_SIZE_BYTES:
        raise ValueError(f"Packet v2 length {len(raw)} != {PACKET_V2_SIZE_BYTES}")
    lo, hi = struct.unpack(_WORD_FMT, raw)
    s_x = lo & 0xFFFF
    s_z = (lo >> 16) & 0xFFFF
    distance = (lo >> 32) & 0xFF
    n_check_x = (lo >> 40) & 0xFF
    n_check_z = (lo >> 48) & 0xFF
    flags = (lo >> 56) & 0xFF
    epoch_id = hi & 0xFFFF
    seq_id = (hi >> 16) & 0xFFFFFFFF
    schema_version = (hi >> 48) & 0xFF
    reserved = (hi >> 56) & 0x7F
    got_par = (hi >> 63) & 1

    if reserved != 0:
        raise ValueError(f"Non-zero reserved bits in hi[62:56]: 0x{reserved:02x}")
    exp_par = _even_parity_bit(lo, hi & 0x7FFFFFFFFFFFFFFF)
    if got_par != exp_par:
        raise ValueError(f"Packet v2 parity mismatch (got={got_par}, expected={exp_par})")

    pkt = SyndromePacketV2(
        s_x=s_x,
        s_z=s_z,
        distance=distance,
        n_check_x=n_check_x,
        n_check_z=n_check_z,
        seq_id=seq_id,
        epoch_id=epoch_id,
        flags=flags,
        schema_version=schema_version,
    )
    _validate_fields(pkt)
    return pkt


def pack_stream_header_v2(*, n_rounds: int, distance: int, n_check_x: int, n_check_z: int) -> bytes:
    if distance not in (3, 5):
        raise ValueError(f"Unsupported distance {distance}")
    return struct.pack(_HEADER_FMT, PACKET_V2_MAGIC, int(n_rounds), PACKET_V2_VERSION, int(n_check_x), int(n_check_z), int(distance), 0)


def unpack_stream_header_v2(raw: bytes) -> Dict[str, int]:
    if len(raw) != PACKET_V2_HEADER_BYTES:
        raise ValueError(f"Header length {len(raw)} != {PACKET_V2_HEADER_BYTES}")
    magic, n_rounds, ver, n_x, n_z, dist, reserved = struct.unpack(_HEADER_FMT, raw)
    if magic != PACKET_V2_MAGIC:
        raise ValueError(f"Invalid v2 magic 0x{magic:08x}; expected 0x{PACKET_V2_MAGIC:08x}")
    if ver != PACKET_V2_VERSION:
        raise ValueError(f"Invalid v2 schema_version {ver}")
    if reserved != 0:
        raise ValueError(f"Non-zero header reserved byte {reserved}")
    return {
        "magic": magic,
        "n_rounds": n_rounds,
        "schema_version": ver,
        "n_check_x": n_x,
        "n_check_z": n_z,
        "distance": dist,
    }


def encode_stream_v2(packets: Sequence[SyndromePacketV2], *, include_header: bool = True) -> bytes:
    if not packets:
        raise ValueError("Packet v2 stream cannot be empty")
    chunks: List[bytes] = []
    if include_header:
        p0 = packets[0]
        chunks.append(
            pack_stream_header_v2(
                n_rounds=len(packets),
                distance=p0.distance,
                n_check_x=p0.n_check_x,
                n_check_z=p0.n_check_z,
            )
        )
    for pkt in packets:
        chunks.append(pack_packet_v2(pkt))
    return b"".join(chunks)


def decode_stream_v2(raw: bytes, *, has_header: bool = True) -> Tuple[List[SyndromePacketV2], Dict[str, int]]:
    if not raw:
        raise ValueError("Empty Packet v2 stream")
    offset = 0
    header: Dict[str, int] | None = None
    if has_header:
        if len(raw) < PACKET_V2_HEADER_BYTES:
            raise ValueError("Truncated Packet v2 header")
        header = unpack_stream_header_v2(raw[:PACKET_V2_HEADER_BYTES])
        offset = PACKET_V2_HEADER_BYTES
    body = raw[offset:]
    if not body or (len(body) % PACKET_V2_SIZE_BYTES != 0):
        raise ValueError(f"Packet v2 body length {len(body)} is empty or not a multiple of {PACKET_V2_SIZE_BYTES}")
    n = len(body) // PACKET_V2_SIZE_BYTES
    if header is not None and n != header["n_rounds"]:
        raise ValueError(f"Header n_rounds={header['n_rounds']} != decoded packet count {n}")

    packets: List[SyndromePacketV2] = []
    for i in range(n):
        pkt = unpack_packet_v2(body[i * PACKET_V2_SIZE_BYTES : (i + 1) * PACKET_V2_SIZE_BYTES])
        if header is not None:
            if pkt.distance != header["distance"] or pkt.n_check_x != header["n_check_x"] or pkt.n_check_z != header["n_check_z"]:
                raise ValueError(f"Packet {i} metadata mismatches v2 stream header")
        if i > 0:
            prev = packets[-1]
            if pkt.seq_id != ((prev.seq_id + 1) & 0xFFFFFFFF):
                raise ValueError(f"Sequence gap/duplicate at packet {i}: prev={prev.seq_id}, cur={pkt.seq_id}")
            if pkt.epoch_id < prev.epoch_id:
                raise ValueError(f"Epoch regression at packet {i}: prev={prev.epoch_id}, cur={pkt.epoch_id}")
        packets.append(pkt)

    stats = {
        "total_packets": n,
        "distance": packets[0].distance,
        "n_check_x": packets[0].n_check_x,
        "n_check_z": packets[0].n_check_z,
        "invalid_packets": sum(0 if p.is_valid else 1 for p in packets),
        "dropout_packets": sum(1 if (p.flags & FLAG_V2_DROPOUT) else 0 for p in packets),
    }
    return packets, stats
