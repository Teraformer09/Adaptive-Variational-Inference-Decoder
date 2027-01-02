"""Phase 10 performance test (T107): Software decoder & shadow-bank switch latency."""

from __future__ import annotations

import time

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import load_code_profile


def test_decoder_and_shadow_switch_latency_recorded():
    for d in (3, 5):
        prof = load_code_profile(d)
        w = probs_to_q7_8_vector(np.full(prof.n_data, 0.015))
        sx = np.zeros(prof.n_x_checks, dtype=np.uint8)
        sz = np.zeros(prof.n_z_checks, dtype=np.uint8)
        t0 = time.perf_counter()
        res = decode_xz_fusion(prof, sx, sz, w, w, max_iter=5)
        dec_ms = (time.perf_counter() - t0) * 1000.0

        bank = ShadowBankManager(w)
        t1 = time.perf_counter()
        ok = bank.stage_and_commit(w + 8, confidence=0.9, min_confidence=0.35, safe_boundary=True)
        sw_us = (time.perf_counter() - t1) * 1e6
        print(f"T107 d={d} decode_ms={dec_ms:.3f} bank_switch_us={sw_us:.2f}")
        assert ok is True
        assert res["flip_logical_x"] == 0 and res["flip_logical_z"] == 0
