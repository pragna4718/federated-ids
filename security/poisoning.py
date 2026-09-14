"""
security/poisoning.py
======================
Gap 2 — FL Security: Model Update Poisoning Attacks

Simulates malicious FL clients that send manipulated model updates
to degrade the global model. Two attack strategies:

  1. gradient_scaling — multiply weight update delta by a large factor
     This amplifies the malicious client's influence on aggregation.
     Simple, effective, and realistic (insider threat model).

  2. sign_flip — flip the sign of the weight update delta
     Pushes the global model in the opposite direction of learning.
     Equivalent to targeted model poisoning.

The "delta" (update) is:
  Δ_k = W_after_local_training - W_before (global weights)

Malicious clients poison this delta before upload.

Usage:
  poisoner = GradientScalingAttack(scale_factor=10.0)
  poisoned_weights = poisoner.poison(local_weights, global_weights)

Author: Federated-IDS Project – Gap 2
"""

import json
from typing import List

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Base attack class
# ─────────────────────────────────────────────────────────────────────────────

class PoisoningAttack:
    """Abstract base class for FL poisoning attacks."""
    name = "base"

    def poison(
        self,
        local_weights: List[np.ndarray],
        global_weights: List[np.ndarray],
    ) -> List[np.ndarray]:
        raise NotImplementedError

    def config(self) -> dict:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Attack 1: Gradient scaling
# ─────────────────────────────────────────────────────────────────────────────

class GradientScalingAttack(PoisoningAttack):
    """
    Scale the weight update delta by a large factor.

    Δ_malicious = global + scale_factor × (local - global)

    This amplifies the malicious client's influence on aggregation,
    causing the global model to shift dramatically in the direction
    of the malicious gradient.

    Realistic threat: insider employee at one organisation.
    """
    name = "gradient_scaling"

    def __init__(self, scale_factor: float = 10.0):
        self.scale_factor = scale_factor

    def poison(
        self,
        local_weights: List[np.ndarray],
        global_weights: List[np.ndarray],
    ) -> List[np.ndarray]:
        return [
            g + self.scale_factor * (l - g)
            for l, g in zip(local_weights, global_weights)
        ]

    def config(self) -> dict:
        return {"attack": self.name, "scale_factor": self.scale_factor}


# ─────────────────────────────────────────────────────────────────────────────
# Attack 2: Sign flip
# ─────────────────────────────────────────────────────────────────────────────

class SignFlipAttack(PoisoningAttack):
    """
    Flip the sign of the weight update delta.

    Δ_malicious = global - (local - global) = 2×global - local

    Pushes the global model in the opposite direction of normal training.
    """
    name = "sign_flip"

    def poison(
        self,
        local_weights: List[np.ndarray],
        global_weights: List[np.ndarray],
    ) -> List[np.ndarray]:
        return [
            2 * g - l
            for l, g in zip(local_weights, global_weights)
        ]

    def config(self) -> dict:
        return {"attack": self.name}


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_attack(attack_type: str, **kwargs) -> PoisoningAttack:
    attacks = {
        "gradient_scaling": GradientScalingAttack,
        "sign_flip": SignFlipAttack,
    }
    if attack_type not in attacks:
        raise ValueError(f"Unknown attack: {attack_type}. Choose from {list(attacks)}")
    return attacks[attack_type](**kwargs)


def select_malicious_clients(
    n_clients: int,
    malicious_fraction: float,
    random_state: int = 42,
) -> List[int]:
    """Randomly select which client IDs are malicious."""
    rng = np.random.default_rng(random_state)
    n_malicious = max(1, int(n_clients * malicious_fraction))
    return sorted(rng.choice(n_clients, size=n_malicious, replace=False).tolist())
