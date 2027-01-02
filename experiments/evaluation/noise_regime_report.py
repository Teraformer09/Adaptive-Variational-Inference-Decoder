"""Per-Regime & Per-Mechanism Aggregation Report Helper (AVID V4.2)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def summarize_by_regime(rows: Sequence[Dict[str, Any]], mode_names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    regimes = sorted({str(r["true_regime"]) for r in rows})
    out: Dict[str, Dict[str, Any]] = {}
    for reg in regimes:
        sub = [r for r in rows if str(r["true_regime"]) == reg]
        entry: Dict[str, Any] = {"n_episodes": len(sub), "modes": {}}
        for m in mode_names:
            z_vals = [float(r["modes"][m]["z_ler"]) for r in sub if m in r.get("modes", {})]
            x_vals = [float(r["modes"][m]["x_ler"]) for r in sub if m in r.get("modes", {})]
            entry["modes"][m] = {
                "z_ler_mean": float(np.mean(z_vals)) if z_vals else 0.0,
                "x_ler_mean": float(np.mean(x_vals)) if x_vals else 0.0,
            }
        out[reg] = entry
    return out
