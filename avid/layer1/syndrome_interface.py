"""Layer 1 Syndrome Interface routing d=3 v1 vs d=3/d=5 v2 cleanly."""

from __future__ import annotations

from typing import Sequence

from simulation.packet.packet_codec_v1 import decode_v1_stream, encode_d3_v1_stream
from simulation.packet.packet_codec_v2 import SyndromePacketV2, decode_stream_v2, encode_stream_v2


def encode_for_profile(
    s_x_masks: Sequence[int],
    s_z_masks: Sequence[int],
    *,
    distance: int,
    n_check_x: int,
    n_check_z: int,
    epoch_id: int = 0,
    use_v2: bool = True,
) -> bytes:
    if not use_v2:
        return encode_d3_v1_stream(s_x_masks, s_z_masks, distance=distance, epoch_id=epoch_id)
    pkts = [
        SyndromePacketV2(
            s_x=int(sx),
            s_z=int(sz),
            distance=distance,
            n_check_x=n_check_x,
            n_check_z=n_check_z,
            seq_id=r,
            epoch_id=epoch_id,
        )
        for r, (sx, sz) in enumerate(zip(s_x_masks, s_z_masks))
    ]
    return encode_stream_v2(pkts, include_header=True)
