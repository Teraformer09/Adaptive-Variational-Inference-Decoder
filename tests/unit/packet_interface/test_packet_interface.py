"""T52 — Unit tests for syndrome_packet_v2, encoder, decoder & syndrome_interface (d=3/d=5)."""

from pathlib import Path
import pytest
import yaml

from avid.layer1.syndrome_interface import encode_for_profile
from avid.layer1.syndrome_packet_decoder import decode_stream_v2, decode_v1_stream
from avid.layer1.syndrome_packet_encoder import SyndromePacketV2, encode_d3_v1_stream, encode_stream_v2

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_packet_interface_v1_and_v2_golden_roundtrips() -> None:
    spec = yaml.safe_load((REPO_ROOT / "architecture/contracts/syndrome_packet_v2.yaml").read_text())
    assert spec["contract_id"] == "syndrome_packet_v2"

    raw_v1 = encode_for_profile([3, 5], [1, 2], distance=3, n_check_x=4, n_check_z=4, use_v2=False)
    pkts1, _ = decode_v1_stream(raw_v1)
    assert [p.s_x for p in pkts1] == [3, 5]

    raw_v2 = encode_for_profile([0xAAA, 0x555], [0x123, 0xFFF], distance=5, n_check_x=12, n_check_z=12, use_v2=True)
    pkts2, st = decode_stream_v2(raw_v2)
    assert st["distance"] == 5 and st["n_check_x"] == 12
    assert pkts2[0].s_x == 0xAAA and pkts2[1].s_z == 0xFFF
    assert encode_d3_v1_stream([0], [0], distance=3)
    assert encode_stream_v2([SyndromePacketV2(1, 2, 3, 4, 4, 0)])

    with pytest.raises(ValueError, match="d=3 only"):
        encode_for_profile([0], [0], distance=5, n_check_x=12, n_check_z=12, use_v2=False)
