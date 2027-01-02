"""WP 3.2 & 3.5 / Gates G4–G7 — Dynamics Pulse -> Twirled Aer -> AVID Trajectory Integration Test."""

from __future__ import annotations

from pathlib import Path

from simulation.packet.packet_codec_v2 import SyndromePacketV2, decode_stream_v2, encode_stream_v2
from simulation.stimulus.hardware.adapters.circuit_to_stimulus import (
    generate_circuit_stimulus_trajectory,
)
from simulation.stimulus.hardware.adapters.stimulus_to_avid import trajectory_to_avid_shot_stream
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.cross_path.pulse_to_noise_bridge import (
    build_pulse_derived_events_for_edges,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_dynamics_pulse_events_flow_through_trajectory_to_v2_packets() -> None:
    cal = load_calibration_from_json(FIXTURE_D3)
    pulse_res, twirled_events = build_pulse_derived_events_for_edges(
        cal,
        [(9, 0), (13, 0)],
        drive_amp_q0_hz=5.0e5,
        zz_hz=2.0e5,
        xx_hz=3.0e4,
        timesteps=20,
    )
    assert len(pulse_res) == 2
    assert len(twirled_events) > 0
    assert all(ev.provenance_label == "pulse_hamiltonian_twirl" for ev in twirled_events)

    traj = generate_circuit_stimulus_trajectory(
        3,
        cal,
        trajectory_id="dyn_to_avid_d3",
        rounds=2,
        shots=32,
        seed=2026,
        correlated_events=twirled_events,
    )
    assert traj.noise_metadata["correlated_audit_count"] == 2
    assert traj.truth_sidecar is not None
    # Inference dict must NEVER contain hidden truth keys
    inf_dict = traj.to_inference_dict()
    assert "truth_sidecar" not in inf_dict
    assert "logical_outcomes" not in inf_dict
    assert "injected_faults" not in inf_dict

    shot = trajectory_to_avid_shot_stream(traj, shot_index=0, epoch_id=0)
    pkts = [
        SyndromePacketV2(s_x=sx, s_z=sz, distance=3, n_check_x=4, n_check_z=4, seq_id=r, epoch_id=0)
        for r, (sx, sz) in enumerate(zip(shot["s_x_masks"], shot["s_z_masks"]))
    ]
    decoded, stats = decode_stream_v2(encode_stream_v2(pkts))
    assert decoded == pkts
    assert stats["total_packets"] == 2
