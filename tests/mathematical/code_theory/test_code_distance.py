"""T4 — Exhaustive GF(2) minimum code distance verification for d=3 and d=5."""

from architecture.code_model.code_validator import find_min_logical_distance_exact
from simulation.reference.code_model.code_registry import load_code_profile


def test_exact_code_distance_d3_and_d5() -> None:
    # Exhaustive bitmask search verifies NO weight < d logical operator exists
    p3 = load_code_profile(3)
    ev3_x = find_min_logical_distance_exact(p3.code.Hz, p3.code.Hx, max_weight=3)
    ev3_z = find_min_logical_distance_exact(p3.code.Hx, p3.code.Hz, max_weight=3)
    assert ev3_x["distance"] == 3 and ev3_x["exact_exhaustive"] is True
    assert ev3_z["distance"] == 3 and ev3_z["exact_exhaustive"] is True

    p5 = load_code_profile(5)
    ev5_x = find_min_logical_distance_exact(p5.code.Hz, p5.code.Hx, max_weight=5)
    ev5_z = find_min_logical_distance_exact(p5.code.Hx, p5.code.Hz, max_weight=5)
    assert ev5_x["distance"] == 5 and ev5_x["exact_exhaustive"] is True
    assert ev5_z["distance"] == 5 and ev5_z["exact_exhaustive"] is True
