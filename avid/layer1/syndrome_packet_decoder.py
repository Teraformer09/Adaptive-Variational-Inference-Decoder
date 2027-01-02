"""Layer 1 Syndrome Packet Decoder (re-exports canonical v1 & v2 codecs)."""

from simulation.packet.packet_codec_v1 import decode_v1_stream
from simulation.packet.packet_codec_v2 import decode_stream_v2

__all__ = ["decode_v1_stream", "decode_stream_v2"]
