"""Logical labels in the AVID-DQ generator must not change under stabilizers."""

import numpy as np

from scripts.avid_dq.collect_dataset import _build_min_weight_lookup, _syndrome_to_reference_correction
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code

CODE = build_rotated_d3_code()


def _bits(mask):
    return np.array([(mask >> q) & 1 for q in range(9)], dtype=np.uint8)


def _check(check_h, stab_h, detect, flip):
    table = _build_min_weight_lookup(check_h)
    # Stabilizers of the same type as the error never change its class.
    assert not ((stab_h @ detect) % 2).any()
    for err in range(512):
        e = _bits(err)
        syn = int(sum(int(v) << i for i, v in enumerate((check_h @ e) % 2)))
        label = int(detect @ e) % 2
        corr = _bits(_syndrome_to_reference_correction(detect, flip, table, syn, label))
        assert np.array_equal((check_h @ corr) % 2, (check_h @ e) % 2)
        assert int(detect @ (corr ^ e)) % 2 == 0


def test_z_error_labels_and_reference_correction():
    _check(CODE.Hx, CODE.Hz, CODE.logical_X[0], CODE.logical_Z[0])


def test_x_error_labels_and_reference_correction():
    _check(CODE.Hz, CODE.Hx, CODE.logical_Z[0], CODE.logical_X[0])
