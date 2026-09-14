"""
privacy/differential_privacy.py
=================================
Gap 2 — Differential Privacy for Federated Learning

Implements update-level Gaussian differential privacy for FL:
  w_noisy = clip(w, C) + N(0, (σ·C)²)

where:
  C = clipping norm   (bounds sensitivity)
  σ = noise multiplier (controls privacy level)

IMPORTANT LIMITATION (documented honestly):
  This implements Gaussian noise on weight updates, which approximates
  user-level DP. It does NOT provide formal (ε, δ)-DP guarantees without
  full accounting of privacy budget across rounds and clients.
  A formal implementation would require the Opacus library or similar.
  We document the σ → approximate privacy relationship clearly.

  Reference: Abadi et al. (2016) "Deep Learning with Differential Privacy"

Author: Federated-IDS Project – Gap 2
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Core DP operations
# ─────────────────────────────────────────────────────────────────────────────

def clip_weights(weights: List[np.ndarray], clip_norm: float) -> List[np.ndarray]:
    """
    Clip a list of weight arrays to have L2 norm ≤ clip_norm.

    This bounds the sensitivity of each client's contribution,
    which is required for differential privacy guarantees.
    """
    flat = np.concatenate([w.flatten() for w in weights])
    total_norm = float(np.linalg.norm(flat))
    if total_norm > clip_norm:
        scale = clip_norm / total_norm
        return [w * scale for w in weights]
    return [w.copy() for w in weights]


def add_gaussian_noise(
    weights: List[np.ndarray],
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """
    Add calibrated Gaussian noise to weight arrays.

    Noise std = noise_multiplier × clip_norm
    This is the standard DP-SGD noise calibration.

    Parameters
    ----------
    weights          : list of numpy arrays (clipped weight update)
    clip_norm        : sensitivity bound (L2 clip norm)
    noise_multiplier : σ (controls privacy-utility tradeoff)
    rng              : numpy random generator (for reproducibility)
    """
    std = noise_multiplier * clip_norm
    return [w + rng.normal(0, std, w.shape).astype(w.dtype) for w in weights]


def dp_privatise_update(
    weights: List[np.ndarray],
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """
    Apply full DP privatisation: clip then add Gaussian noise.

    This is the core operation applied to each client's weight update
    before it is sent to the aggregation server.
    """
    clipped = clip_weights(weights, clip_norm)
    noisy   = add_gaussian_noise(clipped, clip_norm, noise_multiplier, rng)
    return noisy


# ─────────────────────────────────────────────────────────────────────────────
# Privacy budget approximation (for documentation only)
# ─────────────────────────────────────────────────────────────────────────────

def approximate_privacy_level(noise_multiplier: float, clip_norm: float) -> str:
    """
    Return a qualitative privacy level label for documentation.

    This is NOT a formal ε computation. It is a heuristic description
    for report generation only.

    σ < 0.01  → Very low privacy (mostly utility)
    σ = 0.01  → Low privacy
    σ = 0.1   → Medium privacy
    σ ≥ 0.5   → High privacy (significant utility loss)
    """
    σ = noise_multiplier
    if σ < 0.005:
        return "None (σ≈0)"
    elif σ < 0.02:
        return f"Low (σ={σ})"
    elif σ < 0.15:
        return f"Medium (σ={σ})"
    else:
        return f"High (σ={σ})"


def dp_config_summary(clip_norm: float, noise_multiplier: float) -> Dict:
    """Return a summary dict for logging and reports."""
    return {
        "mechanism":         "Gaussian (update-level)",
        "clip_norm":         clip_norm,
        "noise_multiplier":  noise_multiplier,
        "noise_std":         round(noise_multiplier * clip_norm, 6),
        "privacy_level":     approximate_privacy_level(noise_multiplier, clip_norm),
        "formal_guarantee":  False,
        "limitation":        (
            "This implementation adds calibrated Gaussian noise to weight updates "
            "but does not provide formal (ε,δ)-DP guarantees. Privacy budget "
            "accounting across rounds is not implemented."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sweep utilities
# ─────────────────────────────────────────────────────────────────────────────

DP_NOISE_LEVELS = {
    "none":   0.0,
    "low":    0.01,
    "medium": 0.1,
    "high":   0.5,
}

DP_CLIP_NORM_DEFAULT = 1.0
