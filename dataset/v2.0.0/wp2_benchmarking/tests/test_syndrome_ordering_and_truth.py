"""Verification of exact CSS X/Z check ordering: Hx*ez^fx == sx and Hz*ex^fz == sz."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code


def test_syndrome_bit_ordering_matches_parity_checks() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]
    code = build_rotated_d3_code()
    Hx = np.asarray(code.Hx, dtype=np.uint8)
    Hz = np.asarray(code.Hz, dtype=np.uint8)

    with (main_dir / "avid_dq_inputs_shots.csv").open("r", encoding="utf-8") as f_in, (
        main_dir / "avid_dq_truth_targets.csv"
    ).open("r", encoding="utf-8") as f_tr:
        for idx, (rin, rtr) in enumerate(zip(csv.DictReader(f_in), csv.DictReader(f_tr))):
            if idx >= 1024:
                break
            ez = np.array([(int(rtr["err_z_mask"]) >> q) & 1 for q in range(9)], dtype=np.uint8)
            ex = np.array([(int(rtr["err_x_mask"]) >> q) & 1 for q in range(9)], dtype=np.uint8)
            sx_bits = (Hx @ ez) & 1
            sz_bits = (Hz @ ex) & 1
            calc_sx = sum(int(sx_bits[c]) << c for c in range(4)) ^ int(rtr["readout_flip_x"])
            calc_sz = sum(int(sz_bits[c]) << c for c in range(4)) ^ int(rtr["readout_flip_z"])
            assert calc_sx == int(rin["s_x"])
            assert calc_sz == int(rin["s_z"])
