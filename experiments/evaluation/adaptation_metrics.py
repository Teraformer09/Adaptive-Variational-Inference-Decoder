"""Adaptation Overhead & Commit Telemetry Metrics (AVID V4)."""

from __future__ import annotations

from typing import Dict, List


def summarize_commit_log(commit_log: List[Dict[str, object]]) -> Dict[str, object]:
    n_total = len(commit_log)
    n_committed = sum(1 for c in commit_log if c.get("committed"))
    return {
        "n_proposals": n_total,
        "n_committed": n_committed,
        "n_rejected_or_held": n_total - n_committed,
        "commit_rate": float(n_committed / n_total) if n_total else 0.0,
    }
