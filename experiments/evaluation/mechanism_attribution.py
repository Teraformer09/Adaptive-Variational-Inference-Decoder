"""Mechanism Attribution & False Single/Pair Attribution Evaluator (AVID V4 — E4)."""

from __future__ import annotations

from typing import Dict, Sequence


def compute_mechanism_attribution(
    true_labels: Sequence[str],
    pred_labels: Sequence[str],
) -> Dict[str, object]:
    if len(true_labels) != len(pred_labels) or not true_labels:
        raise ValueError("true_labels and pred_labels must be non-empty and equal length")
    classes = ("R_S", "R_P", "R_B")
    cm = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(true_labels, pred_labels):
        if t in cm and p in cm[t]:
            cm[t][p] += 1
    n = len(true_labels)
    acc = sum(1 for t, p in zip(true_labels, pred_labels) if t == p) / n
    n_true_s = sum(1 for t in true_labels if t == "R_S")
    n_true_p = sum(1 for t in true_labels if t == "R_P")
    false_pair = cm["R_S"]["R_P"] / n_true_s if n_true_s else 0.0
    false_single = cm["R_P"]["R_S"] / n_true_p if n_true_p else 0.0
    return {
        "n_samples": n,
        "accuracy": float(acc),
        "false_pair_attribution_rate": float(false_pair),
        "false_single_attribution_rate": float(false_single),
        "confusion_matrix": cm,
    }
