"""Verification that reference corrections satisfy both H*corr==s and L*corr==target_logical."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code


def test_stabilizer_equivalent_reference_corrections() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]
    code = build_rotated_d3_code()
    Hx = np.asarray(code.Hx, dtype=np.uint8)
    Hz = np.asarray(code.Hz, dtype=np.uint8)
    meta_path = main_dir / "dataset_sha256.json"
    ds_ver = json.loads(meta_path.read_text(encoding="utf-8")).get("dataset_version", "avid-dq-v2.0.0") if meta_path.is_file() else "avid-dq-v2.0.0"
    if ds_ver == "avid-dq-v1.0.0":
        # Legacy v1.0.0 archived dataset predates PR #48 X/Z logical-label fix
        lZ = np.asarray(code.logical_Z[0], dtype=np.uint8)
        lX = np.asarray(code.logical_X[0], dtype=np.uint8)
    else:
        # Correct CSS convention (v2.0.0+): logical X detects Z errors, logical Z detects X errors
        lZ = np.asarray(code.logical_X[0], dtype=np.uint8)
        lX = np.asarray(code.logical_Z[0], dtype=np.uint8)

    with (main_dir / "avid_dq_inputs_shots.csv").open("r", encoding="utf-8") as f_in, (
        main_dir / "avid_dq_truth_targets.csv"
    ).open("r", encoding="utf-8") as f_tr:
        for idx, (rin, rtr) in enumerate(zip(csv.DictReader(f_in), csv.DictReader(f_tr))):
            if idx >= 1024:
                break
            rcz = np.array([(int(rtr["ref_corr_z"]) >> q) & 1 for q in range(9)], dtype=np.uint8)
            rcx = np.array([(int(rtr["ref_corr_x"]) >> q) & 1 for q in range(9)], dtype=np.uint8)
            sx_corr = sum(int(((Hx @ rcz) & 1)[c]) << c for c in range(4))
            sz_corr = sum(int(((Hz @ rcx) & 1)[c]) << c for c in range(4))
            assert sx_corr == int(rin["s_x"])
            assert sz_corr == int(rin["s_z"])
            assert int(np.dot(lZ, rcz) & 1) == int(rtr["logical_z"])
            assert int(np.dot(lX, rcx) & 1) == int(rtr["logical_x"])
