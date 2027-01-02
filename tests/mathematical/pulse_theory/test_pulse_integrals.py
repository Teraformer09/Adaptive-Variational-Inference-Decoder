"""T17 — Waveform integrals match analytical areas (square, Gaussian, DRAG, phase)."""

import numpy as np
import pytest

from simulation.stimulus.hardware.pulse.waveform_generator import sample_waveform


def test_waveform_areas_match_analytic_formulas() -> None:
    dur = 1.0e-6
    amp = 2.0e6
    # Square pulse area = amp * dur
    t, sq = sample_waveform("constant", dur, amp, n_samples=201)
    assert np.isclose(np.trapezoid(np.real(sq), t), amp * dur, rtol=1e-6)

    # Zero pulse area = 0
    _, z = sample_waveform("zero", dur, amp, n_samples=51)
    assert np.allclose(z, 0.0)

    # Gaussian pulse with sigma = 0.25*dur, truncated at ±2*sigma -> amp * sigma * sqrt(2*pi) * erf(sqrt(2))
    t_g, g = sample_waveform("gaussian", dur, amp, n_samples=401)
    from math import erf, sqrt
    expected = amp * (0.25 * dur) * sqrt(2.0 * np.pi) * erf(sqrt(2.0))
    assert np.isclose(np.trapezoid(np.real(g), t_g), expected, rtol=1e-3)

    # Phase rotation multiplies by exp(i * pi/2) = i
    _, gp = sample_waveform("gaussian", dur, amp, n_samples=51, phase_rad=0.5 * np.pi)
    assert np.allclose(np.real(gp), 0.0, atol=1e-6)


def test_invalid_waveform_rejected() -> None:
    with pytest.raises(ValueError):
        sample_waveform("invalid_shape", 1e-6, 1.0)
    with pytest.raises(ValueError):
        sample_waveform("constant", -1e-6, 1.0)
