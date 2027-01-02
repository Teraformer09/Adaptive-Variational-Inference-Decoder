"""Unit tests for the label-hidden native C++/Verilator R2D2-SC protocol & 6 generalisation scenarios."""

from __future__ import annotations

import struct

import numpy as np

from scripts.run_v4_native_sc_bd_benchmark import (
    ALL_SCENARIOS,
    NM_CROSSTALK_PAIRS,
    SUITE_B_SCENARIOS,
    _theta_for_round,
    alias_match_rate,
    compute_sx_d3,
    compute_sz_d3,
    generate_stream_and_telemetry,
    pack_packet_u64,
)


def test_syndrome_parity_and_packet_layout_match_daemon() -> None:
    # Single-qubit Z signatures matching noise_model.cpp NM_EVENT_SIGNATURES
    expected_z = [0x1, 0x3, 0x2, 0x4, 0x6, 0x2, 0x4, 0xC, 0x8]
    for q, exp in enumerate(expected_z):
        assert compute_sx_d3(1 << q) == exp
    # Single-qubit X signatures matching noise_model.cpp NM_EVENT_SIGNATURES_Z_BASIS
    expected_x = [0x1, 0x1, 0x2, 0x5, 0x9, 0xA, 0x4, 0x8, 0x8]
    for q, exp in enumerate(expected_x):
        assert compute_sz_d3(1 << q) == exp
    # Pair (4,5) aliases single Z_3 -> both yield 0x4!
    assert compute_sx_d3((1 << 4) | (1 << 5)) == compute_sx_d3(1 << 3) == 0x4
    assert len(NM_CROSSTALK_PAIRS) == 12
    # Packet layout: sx[3:0], sz[7:4], flags[15:8], epoch[31:16], seq[63:32]
    w = pack_packet_u64(0xA, 0x5, 1234, epoch_id=7, flags=0x01)
    assert (w & 0xF) == 0xA
    assert ((w >> 4) & 0xF) == 0x5
    assert ((w >> 8) & 0xFF) == 0x01
    assert ((w >> 16) & 0xFFFF) == 7
    assert ((w >> 32) & 0xFFFFFFFF) == 1234


def test_alias_match_identity() -> None:
    a = alias_match_rate(0.012, 0.075, 0.004)
    lhs = (1.0 - 2.0 * a) * (1.0 - 2.0 * 0.004)
    rhs = (1.0 - 2.0 * 0.012) * (1.0 - 2.0 * 0.075)
    assert abs(lhs - rhs) < 1e-12


def test_all_12_scenarios_and_adversarial_telemetry_no_labels() -> None:
    assert len(ALL_SCENARIOS) == 12
    assert len(SUITE_B_SCENARIOS) == 6
    forbidden = {"scenario", "true_mech", "err_z", "err_x", "true_theta", "label"}
    for sc, _ in ALL_SCENARIOS:
        stim_b, truth_b, tel = generate_stream_and_telemetry(sc, 124815, 512, 256)
        assert len(stim_b) == 512 * 8
        assert len(truth_b) == 512 * 2
        assert len(tel) == 2
        for entry in tel:
            assert forbidden.isdisjoint(entry.keys())
        # Verify first 16 packets have valid syndrome matching truth_b
        for i in range(16):
            pkt = struct.unpack_from("<Q", stim_b, i * 8)[0]
            ez = struct.unpack_from("<H", truth_b, i * 2)[0]
            assert (pkt & 0xF) == compute_sx_d3(ez)

    # Confirm adversarial decoy direction in Suite B
    _, _, tel_pair_spoof = generate_stream_and_telemetry("gen3_pair_with_alias_like_telemetry", 124815, 1024, 256)
    _, _, tel_single_spoof = generate_stream_and_telemetry("gen4_single_with_simul_gate_telemetry", 124815, 1024, 256)
    assert np.mean([t["zz_est_hz"] for t in tel_pair_spoof]) < np.mean([t["zz_est_hz"] for t in tel_single_spoof])

    # Confirm mid-trajectory drift changes error distribution within one trajectory
    tz_early, _ = _theta_for_round("gen2_mid_traj_mixture_drift", 0, 4096, False)
    tz_late, _ = _theta_for_round("gen2_mid_traj_mixture_drift", 4095, 4096, False)
    assert tz_early[3] > tz_late[3] and tz_late[9 + 3] > tz_early[9 + 3]
