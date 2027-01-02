"""WP 3.3 / Gate G6 — End-to-End d=3 & d=5 Circuit -> Trajectory -> Packet Round-Trip Tests."""

from __future__ import annotations

from pathlib import Path

from simulation.packet.packet_codec_v1 import decode_v1_stream, encode_d3_v1_stream
from simulation.packet.packet_codec_v2 import (
    SyndromePacketV2,
    decode_stream_v2,
    encode_stream_v2,
)
from simulation.stimulus.hardware.adapters.circuit_to_stimulus import (
    generate_circuit_stimulus_trajectory,
)
from simulation.stimulus.hardware.adapters.stimulus_to_avid import (
    trajectory_to_avid_shot_stream,
)
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"
FIXTURE_D5 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_grid_d5_fixture.json"


def test_d3_and_d5_trajectory_packet_roundtrip() -> None:
    cal3 = load_calibration_from_json(FIXTURE_D3)
    traj3 = generate_circuit_stimulus_trajectory(3, cal3, trajectory_id="rt_d3", rounds=3, shots=16, seed=2026)
    shot3 = trajectory_to_avid_shot_stream(traj3, shot_index=0, epoch_id=1)
    assert shot3["packet_v1_eligible"] is True
    assert shot3["packet_v2_required"] is False

    # v1 round-trip for d=3
    v1_bytes = encode_d3_v1_stream(shot3["s_x_masks"], shot3["s_z_masks"], distance=3, start_seq_id=0, epoch_id=1)
    pkts1, _ = decode_v1_stream(v1_bytes)
    assert [p.s_x for p in pkts1] == shot3["s_x_masks"]
    assert [p.s_z for p in pkts1] == shot3["s_z_masks"]

    # v2 round-trip for d=3
    pkts2_in3 = [
        SyndromePacketV2(s_x=sx, s_z=sz, distance=3, n_check_x=4, n_check_z=4, seq_id=r, epoch_id=1)
        for r, (sx, sz) in enumerate(zip(shot3["s_x_masks"], shot3["s_z_masks"]))
    ]
    pkts2_out3, _ = decode_stream_v2(encode_stream_v2(pkts2_in3))
    assert pkts2_out3 == pkts2_in3

    # d=5 MUST use v2 (never truncated to v1)
    cal5 = load_calibration_from_json(FIXTURE_D5)
    traj5 = generate_circuit_stimulus_trajectory(5, cal5, trajectory_id="rt_d5", rounds=3, shots=16, seed=2026)
    shot5 = trajectory_to_avid_shot_stream(traj5, shot_index=0, epoch_id=2)
    assert shot5["packet_v1_eligible"] is False
    assert shot5["packet_v2_required"] is True

    pkts2_in5 = [
        SyndromePacketV2(s_x=sx, s_z=sz, distance=5, n_check_x=12, n_check_z=12, seq_id=r, epoch_id=2)
        for r, (sx, sz) in enumerate(zip(shot5["s_x_masks"], shot5["s_z_masks"]))
    ]
    pkts2_out5, st5 = decode_stream_v2(encode_stream_v2(pkts2_in5))
    assert pkts2_out5 == pkts2_in5
    assert st5["distance"] == 5 and st5["n_check_x"] == 12 and st5["n_check_z"] == 12
