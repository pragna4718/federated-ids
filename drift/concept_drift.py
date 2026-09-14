"""
drift/concept_drift.py
========================
Gap 5 — Concept Drift Utilities

Helper functions for drift detection and analysis.
The main drift simulation is in gap5_concept_drift.py.
This module provides reusable utilities.

Author: Federated-IDS Project – Gap 5
"""

from typing import Dict, List

import numpy as np


def detect_performance_drop(
    round_metrics: List[Dict],
    window: int = 2,
    threshold: float = 0.05,
) -> List[int]:
    """
    Detect rounds where F1-macro drops by more than threshold over a window.

    Returns list of round indices where significant drops occurred.
    """
    if len(round_metrics) < window + 1:
        return []

    drops = []
    for i in range(window, len(round_metrics)):
        prev_f1 = np.mean([round_metrics[j]["f1_macro"] for j in range(i - window, i)])
        curr_f1 = round_metrics[i]["f1_macro"]
        if prev_f1 - curr_f1 > threshold:
            drops.append(round_metrics[i]["round"])
    return drops


def compute_recovery_rounds(
    round_metrics: List[Dict],
    drift_round: int,
    target_f1: float,
) -> int:
    """
    Count how many rounds after drift_round it takes to reach target_f1.
    Returns -1 if never recovered.
    """
    post_drift = [r for r in round_metrics if r["round"] >= drift_round]
    for r in post_drift:
        if r["f1_macro"] >= target_f1:
            return r["round"] - drift_round
    return -1


def per_period_stats(round_metrics: List[Dict]) -> Dict:
    """
    Compute mean F1 statistics per temporal period.
    """
    period_f1s: Dict[int, List[float]] = {}
    for rm in round_metrics:
        p = rm.get("period", 1)
        period_f1s.setdefault(p, []).append(rm["f1_macro"])

    return {
        str(p): {
            "mean_f1": round(float(np.mean(f1s)), 4),
            "min_f1":  round(float(np.min(f1s)),  4),
            "max_f1":  round(float(np.max(f1s)),  4),
            "n_rounds": len(f1s),
        }
        for p, f1s in sorted(period_f1s.items())
    }
