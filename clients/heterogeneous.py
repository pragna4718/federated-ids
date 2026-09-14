"""
clients/heterogeneous.py
==========================
Gap 1 — Multi-Dimensional Heterogeneity Client Generator

Creates 5 clients with heterogeneity along FOUR dimensions:

  A. Label distribution   — different attack class proportions (already existed)
  B. Feature distribution — synthetic feature shift (different means/variances)
  C. Quantity             — different dataset sizes
  D. Temporal             — assigned to different time periods

  (Optional E) Client capability — different local_epochs per client

Design rationale:
  Real organisations differ not just in WHAT attacks they see (label heterogeneity)
  but also HOW their network traffic looks (feature distribution), HOW MUCH data
  they have (quantity), and WHEN they see traffic (temporal).

  This is a research contribution beyond the basic label-only Non-IID setup.

Feature distribution shift (B) is implemented as:
  Gaussian noise added to selected features per client.
  This simulates different network configurations (e.g., different packet sizes,
  flow durations) across organisations without breaking the shared feature space.

Quantity heterogeneity (C):
  Clients receive different proportions of available data:
    Client 0 (ISP):       40% of its class samples   (large)
    Client 1 (Enterprise): 20% of its class samples  (medium)
    Client 2 (Web):        60% of its class samples  (large)
    Client 3 (Finance):    30% of its class samples  (medium)
    Client 4 (SOC):        10% of its class samples  (small — balanced node)

Author: Federated-IDS Project – Gap 1
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


PROCESSED_DIR = Path(__file__).resolve().parent.parent / "dataset" / "processed"

# ─────────────────────────────────────────────────────────────────────────────
# Multi-dimensional client profiles
# ─────────────────────────────────────────────────────────────────────────────

MULTI_DIM_PROFILES = {
    0: {
        "name":              "ISP_CloudProvider",
        "primary_classes":   [3, 4, 5, 6],      # DoS family
        "quantity_fraction": 0.40,               # 40% of available samples
        "feature_shift_std": 0.5,                # moderate feature noise
        "shifted_features":  [1, 2, 15, 16],     # Flow Duration, Total Fwd/Bwd Pkt, Flow Bytes/s
        "local_epochs":      5,                  # capability: standard
        "temporal_period":   2,                  # Wednesday (DoS era)
        "benign_multiplier": 1.5,
    },
    1: {
        "name":              "Enterprise_IT",
        "primary_classes":   [7, 11, 1],         # FTP/SSH-Patator, Bot
        "quantity_fraction": 0.20,               # 20% — smaller dataset
        "feature_shift_std": 1.0,                # larger feature noise (different network)
        "shifted_features":  [0, 36, 37],        # Destination Port, Fwd/Bwd Packets/s
        "local_epochs":      3,                  # capability: fewer epochs (less compute)
        "temporal_period":   1,                  # Tuesday (BruteForce era)
        "benign_multiplier": 2.0,
    },
    2: {
        "name":              "WebFacing_Company",
        "primary_classes":   [10, 12, 13, 14],   # PortScan, Web Attacks
        "quantity_fraction": 0.60,               # 60% — larger dataset
        "feature_shift_std": 0.3,                # small feature noise (consistent CDN)
        "shifted_features":  [40, 41, 42, 43],   # Packet Length features
        "local_epochs":      5,                  # capability: standard
        "temporal_period":   3,                  # Friday (Web era)
        "benign_multiplier": 1.0,
    },
    3: {
        "name":              "Financial_CriticalInfra",
        "primary_classes":   [2, 8, 9],          # DDoS, Heartbleed, Infiltration
        "quantity_fraction": 0.30,               # 30% — medium dataset
        "feature_shift_std": 0.8,                # notable feature noise (strict filtering)
        "shifted_features":  [66, 67, 68, 69],   # Init_Win_bytes, act_data_pkt
        "local_epochs":      7,                  # capability: more epochs (high compute)
        "temporal_period":   3,                  # Thursday (Advanced era)
        "benign_multiplier": 1.5,
    },
    4: {
        "name":              "Balanced_SOC",
        "primary_classes":   list(range(15)),    # ALL classes
        "quantity_fraction": 0.10,               # 10% per class — intentionally small
        "feature_shift_std": 0.1,                # minimal noise (standardised sensors)
        "shifted_features":  [],                 # no feature shift
        "local_epochs":      5,
        "temporal_period":   3,                  # all periods
        "benign_multiplier": 1.0,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Main generator
# ─────────────────────────────────────────────────────────────────────────────

def create_multidim_clients(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    profiles: Dict = None,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create multi-dimensional heterogeneous client datasets.

    Heterogeneity dimensions applied:
      A. Label  — each client has its primary attack classes
      B. Feature — Gaussian shift on selected feature subsets
      C. Quantity — different fractions of available samples
      D. Temporal — tracked in metadata (used by drift experiments)

    Parameters
    ----------
    X_train, y_train : full preprocessed training arrays
    output_dir       : directory for client shard files
    profiles         : client profile dicts (defaults to MULTI_DIM_PROFILES)
    random_state     : for reproducibility

    Returns
    -------
    List of (X_client, y_client) tuples
    """
    if profiles is None:
        profiles = MULTI_DIM_PROFILES

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    n_classes_total = int(y_train.max()) + 1
    n_features = X_train.shape[1]

    # Collect all class indices
    class_indices = {}
    for cls in range(n_classes_total):
        idx = np.where(y_train == cls)[0]
        class_indices[cls] = idx

    # Benign pool for distribution
    benign_idx = class_indices.get(0, np.array([], dtype=int)).copy()
    rng.shuffle(benign_idx)
    benign_ptr = 0

    client_data = []
    used_class_idx = {cls: 0 for cls in range(n_classes_total)}

    print(f"\n  Creating multi-dimensional heterogeneous clients → {output_dir}")

    for cid, profile in profiles.items():
        name             = profile["name"]
        primary_classes  = profile["primary_classes"]
        qty_frac         = profile["quantity_fraction"]
        shift_std        = profile["feature_shift_std"]
        shifted_feats    = profile["shifted_features"]
        local_epochs     = profile["local_epochs"]
        temporal_period  = profile["temporal_period"]
        benign_mult      = profile["benign_multiplier"]

        X_parts, y_parts = [], []

        # A + C: Collect primary class samples at quantity_fraction rate
        total_attack_samples = 0
        for cls in primary_classes:
            if cls == 0:
                continue  # handle BENIGN separately
            all_cls_idx = class_indices.get(cls, np.array([], dtype=int))
            if len(all_cls_idx) == 0:
                continue
            n_take = max(1, int(len(all_cls_idx) * qty_frac))
            start = used_class_idx[cls]
            end   = min(start + n_take, len(all_cls_idx))
            chosen = all_cls_idx[start:end]
            used_class_idx[cls] = end
            X_parts.append(X_train[chosen])
            y_parts.append(y_train[chosen])
            total_attack_samples += len(chosen)

        # Add BENIGN proportional to attack volume
        n_benign = min(int(total_attack_samples * benign_mult),
                       len(benign_idx) - benign_ptr)
        if n_benign > 0:
            b_chosen = benign_idx[benign_ptr: benign_ptr + n_benign]
            benign_ptr += n_benign
            X_parts.append(X_train[b_chosen])
            y_parts.append(y_train[b_chosen])

        if not X_parts:
            print(f"    ⚠️  client_{cid}: no samples collected — skipping")
            continue

        X_c = np.vstack(X_parts)
        y_c = np.concatenate(y_parts)

        # B: Feature distribution shift (Gaussian noise on selected features)
        if shift_std > 0 and shifted_feats:
            feat_idx = [f for f in shifted_feats if f < n_features]
            noise = rng.normal(0, shift_std, (len(X_c), len(feat_idx)))
            X_c = X_c.copy()
            X_c[:, feat_idx] += noise

        # Shuffle
        perm = rng.permutation(len(X_c))
        X_c, y_c = X_c[perm], y_c[perm]

        # Save
        cdir = output_dir / f"client_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "X_train.npy", X_c)
        np.save(cdir / "y_train.npy", y_c)
        np.save(cdir / "y_train_binary.npy", (y_c > 0).astype(np.int32))

        u, c = np.unique(y_c, return_counts=True)
        meta = {
            "client_id":           cid,
            "name":                name,
            "n_samples":           int(len(X_c)),
            "n_classes":           int(len(u)),
            "heterogeneity": {
                "label":     {"primary_classes": primary_classes, "n_classes": len(u)},
                "feature":   {"shifted_features": shifted_feats, "shift_std": shift_std},
                "quantity":  {"fraction": qty_frac, "n_samples": int(len(X_c))},
                "temporal":  {"temporal_period": temporal_period},
                "capability":{"local_epochs": local_epochs},
            },
            "class_distribution":  {str(int(k)): int(v) for k, v in zip(u, c)},
        }
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"    client_{cid} [{name}]: {len(X_c):,} samples, "
              f"{len(u)} classes, feat-shift-std={shift_std}, "
              f"qty-frac={qty_frac}, local_epochs={local_epochs}")
        client_data.append((X_c, y_c))

    print(f"  Multi-dimensional split complete ✅ ({len(client_data)} clients)")
    return client_data


# ─────────────────────────────────────────────────────────────────────────────
# Heterogeneity summary report
# ─────────────────────────────────────────────────────────────────────────────

def heterogeneity_summary(output_dir: Path) -> Dict:
    """Read all client metadata and compute heterogeneity summary stats."""
    clients = []
    for cdir in sorted(output_dir.glob("client_*")):
        meta_path = cdir / "metadata.json"
        if meta_path.exists():
            clients.append(json.load(open(meta_path)))

    if not clients:
        return {}

    sizes    = [c["n_samples"] for c in clients]
    n_cls    = [c["n_classes"] for c in clients]

    return {
        "n_clients":           len(clients),
        "total_samples":       sum(sizes),
        "quantity_heterogeneity": {
            "min": min(sizes), "max": max(sizes),
            "ratio": round(max(sizes)/max(min(sizes),1), 1),
            "std":   round(float(np.std(sizes)), 0),
        },
        "label_heterogeneity": {
            "min_classes": min(n_cls), "max_classes": max(n_cls),
        },
        "feature_heterogeneity": {
            "clients_with_shift": sum(
                1 for c in clients
                if c.get("heterogeneity", {}).get("feature", {}).get("shift_std", 0) > 0
            ),
        },
        "clients": clients,
    }
