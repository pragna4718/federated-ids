"""
security/defenses.py
======================
Gap 2 — Robust Aggregation Defenses

Implements Byzantine-robust alternatives to vanilla FedAvg:

  1. Coordinate-wise Median (CwMed)
     Aggregates each weight coordinate independently using the median.
     Provably robust to up to (n-1)/2 Byzantine clients.
     Reference: Yin et al. (2018) "Byzantine-Robust Distributed Learning"

  2. Trimmed Mean (TrMean)
     Removes the top and bottom trim_fraction of values per coordinate,
     then averages the remaining values.
     Reference: Yin et al. (2018)

These are simple, effective, and straightforward to implement correctly —
appropriate for a student research project.

Author: Federated-IDS Project – Gap 2
"""

from typing import List, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# FedAvg (reference, already in fl_engine.py — reproduced for completeness)
# ─────────────────────────────────────────────────────────────────────────────

def fedavg_aggregate(
    client_updates: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """Standard FedAvg weighted average."""
    total = sum(n for _, n in client_updates)
    n_arrays = len(client_updates[0][0])
    return [
        sum((n / total) * w[i] for w, n in client_updates)
        for i in range(n_arrays)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate-wise Median
# ─────────────────────────────────────────────────────────────────────────────

def coordinate_median_aggregate(
    client_updates: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """
    Coordinate-wise median aggregation.

    For each weight position, take the median across all clients.
    Ignores sample counts (unweighted) — robust to Byzantine clients.

    Complexity: O(n_clients × n_params × log(n_clients))
    """
    all_weights = [w for w, _ in client_updates]
    n_arrays = len(all_weights[0])
    result = []
    for i in range(n_arrays):
        # Stack: shape (n_clients, *weight_shape)
        stacked = np.stack([w[i] for w in all_weights], axis=0)
        result.append(np.median(stacked, axis=0))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Trimmed Mean
# ─────────────────────────────────────────────────────────────────────────────

def trimmed_mean_aggregate(
    client_updates: List[Tuple[List[np.ndarray], int]],
    trim_fraction: float = 0.1,
) -> List[np.ndarray]:
    """
    Coordinate-wise trimmed mean aggregation.

    For each weight position, remove the top and bottom trim_fraction
    of values across clients, then average the remaining.

    Parameters
    ----------
    client_updates  : list of (weights, n_samples) tuples
    trim_fraction   : fraction trimmed from each end (0.1 = trim 10% each side)

    Robustness: tolerates up to trim_fraction × n_clients Byzantine clients.
    """
    all_weights = [w for w, _ in client_updates]
    n_clients = len(all_weights)
    n_trim = max(1, int(np.floor(trim_fraction * n_clients)))
    n_arrays = len(all_weights[0])

    result = []
    for i in range(n_arrays):
        stacked = np.stack([w[i] for w in all_weights], axis=0)
        # Sort along client axis, trim ends, average
        sorted_w = np.sort(stacked, axis=0)
        trimmed  = sorted_w[n_trim: n_clients - n_trim]
        if len(trimmed) == 0:
            trimmed = sorted_w  # fallback: no trimming possible
        result.append(trimmed.mean(axis=0))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_aggregator(defense: str, **kwargs):
    """
    Return an aggregation function by name.

    Parameters
    ----------
    defense : 'none' | 'fedavg' | 'coordinate_median' | 'trimmed_mean'
    kwargs  : passed to the aggregation function

    Returns
    -------
    callable(client_updates) -> global_weights
    """
    if defense in ("none", "fedavg"):
        return fedavg_aggregate
    elif defense == "coordinate_median":
        return coordinate_median_aggregate
    elif defense == "trimmed_mean":
        trim_fraction = kwargs.get("trim_fraction", 0.1)
        return lambda updates: trimmed_mean_aggregate(updates, trim_fraction)
    else:
        raise ValueError(f"Unknown defense: {defense}. "
                         f"Choose from: none, fedavg, coordinate_median, trimmed_mean")
