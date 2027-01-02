"""Time-Dependent Control Waveform Generator (AVID V4; zero qiskit.pulse)."""

from __future__ import annotations

import numpy as np


def sample_waveform(
    shape: str,
    duration_s: float,
    amplitude_hz: float,
    *,
    n_samples: int = 32,
    phase_rad: float = 0.0,
    drag_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (times_s, complex_envelope_hz) for constant, gaussian, drag, readout_box, or zero."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    t = np.linspace(0.0, duration_s, max(2, int(n_samples)), dtype=float)
    s = shape.lower()
    if s == "zero":
        env = np.zeros_like(t, dtype=np.complex128)
    elif s in ("constant", "readout_box"):
        env = np.full_like(t, amplitude_hz, dtype=np.complex128)
    elif s in ("gaussian", "drag"):
        c = 0.5 * duration_s
        sigma = 0.25 * duration_s
        g = np.exp(-0.5 * ((t - c) / sigma) ** 2)
        if s == "drag":
            dg = -((t - c) / (sigma * sigma)) * g * sigma
            env = amplitude_hz * (g + 1j * drag_beta * dg)
        else:
            env = amplitude_hz * g.astype(np.complex128)
    else:
        raise ValueError(f"Unsupported waveform shape '{shape}'")
    return t, env * np.exp(1j * phase_rad)
