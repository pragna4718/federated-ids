"""
drift/temporal_split.py
=========================
Gap 5 — Temporal / Chronological Data Split for Concept Drift

CICIDS-2017 spans Monday–Friday with distinct attack patterns per day:
  Monday    → BENIGN only
  Tuesday   → FTP-Patator, SSH-Patator (BruteForce)
  Wednesday → DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest
  Thursday  → Web Attacks (BruteForce, XSS, SQL), Infiltration, Bot, Heartbleed
  Friday    → PortScan, DDoS

Since timestamps are not available in the pre-processed numpy arrays,
we simulate temporal ordering by assigning classes to day-based periods
using the known CICIDS-2017 temporal structure.

Temporal Periods:
  Period 1 (Early)   → BENIGN + BruteForce (Mon + Tue)
  Period 2 (Middle)  → BENIGN + DoS (Wednesday)
  Period 3 (Late)    → BENIGN + Web/Bot/Scan/DDoS (Thu + Fri)

This creates a realistic 3-phase concept drift scenario:
  - Rounds 1–3: train on Period 1 (BruteForce era)
  - Drift event: Period 2 data appears (DoS era)
  - Rounds 4–6: continue FL with drifted data
  - Drift event: Period 3 data appears (Web/Scan/DDoS era)
  - Rounds 7–10: adaptation to new distribution

Author: Federated-IDS Project – Gap 5
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# CICIDS-2017 day-based class groupings
# ─────────────────────────────────────────────────────────────────────────────

# Classes assigned to each temporal period (simulated day grouping)
# 0=BENIGN, 1=Bot, 2=DDoS, 3=DoS GoldenEye, 4=DoS Hulk, 5=DoS Slowhttptest,
# 6=DoS slowloris, 7=FTP-Patator, 8=Heartbleed, 9=Infiltration, 10=PortScan,
# 11=SSH-Patator, 12=Web Attack-BF, 13=Web Attack-SQLi, 14=Web Attack-XSS

TEMPORAL_PERIODS = {
    1: {
        "name":     "Period 1 — Early (Mon/Tue: BruteForce era)",
        "classes":  [0, 7, 11],             # BENIGN, FTP-Patator, SSH-Patator
        "days":     "Monday + Tuesday",
    },
    2: {
        "name":     "Period 2 — Middle (Wed: DoS era)",
        "classes":  [0, 3, 4, 5, 6],        # BENIGN, DoS GoldenEye/Hulk/Slowhttp/slowloris
        "days":     "Wednesday",
    },
    3: {
        "name":     "Period 3 — Late (Thu/Fri: Advanced era)",
        "classes":  [0, 1, 2, 8, 9, 10, 12, 13, 14],  # BENIGN, Bot, DDoS, Heartbleed, Infiltration, PortScan, Web
        "days":     "Thursday + Friday",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Temporal split creator
# ─────────────────────────────────────────────────────────────────────────────

def create_temporal_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    periods: Dict = None,
    n_clients: int = 5,
    random_state: int = 42,
) -> Dict:
    """
    Split training data into temporal periods based on attack class groupings.

    Each period contains all samples of the classes active in that era,
    distributed across clients. This simulates the data arriving in
    chronological batches.

    Parameters
    ----------
    X_train, y_train : full training arrays
    output_dir       : root directory for period sub-directories
    periods          : dict of period_id → {classes, name}; defaults to TEMPORAL_PERIODS
    n_clients        : number of federated clients per period

    Returns
    -------
    dict: period_id → {"X": ..., "y": ..., "meta": ..., "client_data": [...]}
    """
    if periods is None:
        periods = TEMPORAL_PERIODS

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    result = {}

    print(f"\n  Creating temporal split → {output_dir}")
    for pid, info in periods.items():
        period_classes = info["classes"]
        period_name    = info["name"]

        # Collect all samples belonging to this period's classes
        mask = np.isin(y_train, period_classes)
        X_p  = X_train[mask]
        y_p  = y_train[mask]

        # Shuffle
        idx = rng.permutation(len(X_p))
        X_p, y_p = X_p[idx], y_p[idx]

        # Distribute samples to n_clients (round-robin per class)
        client_data = [[] for _ in range(n_clients)]
        client_labels= [[] for _ in range(n_clients)]
        for cls in period_classes:
            cls_idx = np.where(y_p == cls)[0]
            rng.shuffle(cls_idx)
            splits = np.array_split(cls_idx, n_clients)
            for cid, shard in enumerate(splits):
                client_data[cid].extend(X_p[shard].tolist())
                client_labels[cid].extend(y_p[shard].tolist())

        period_dir = output_dir / f"period_{pid}"
        period_dir.mkdir(parents=True, exist_ok=True)

        # Save period-level arrays
        np.save(period_dir / "X_train.npy", X_p)
        np.save(period_dir / "y_train.npy", y_p)

        # Save per-client shards
        client_splits = []
        for cid in range(n_clients):
            if len(client_data[cid]) == 0:
                continue
            X_c = np.array(client_data[cid], dtype=np.float64)
            y_c = np.array(client_labels[cid], dtype=np.int32)
            cdir = period_dir / f"client_{cid}"
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "X_train.npy", X_c)
            np.save(cdir / "y_train.npy", y_c)
            u, c = np.unique(y_c, return_counts=True)
            meta = {
                "client_id": cid, "period": pid, "n_samples": int(len(X_c)),
                "n_classes": int(len(u)),
                "class_dist": {str(int(k)): int(v) for k, v in zip(u, c)},
            }
            with open(cdir / "metadata.json", "w") as f:
                json.dump(meta, f, indent=2)
            client_splits.append((X_c, y_c))

        u, c = np.unique(y_p, return_counts=True)
        meta_period = {
            "period_id":    pid,
            "name":         period_name,
            "days":         info.get("days", ""),
            "classes":      period_classes,
            "n_samples":    int(len(X_p)),
            "n_classes":    int(len(u)),
            "class_dist":   {str(int(k)): int(v) for k, v in zip(u, c)},
        }
        with open(period_dir / "period_meta.json", "w") as f:
            json.dump(meta_period, f, indent=2)

        result[pid] = {
            "X": X_p, "y": y_p,
            "meta": meta_period,
            "client_data": client_splits,
            "period_dir": period_dir,
        }
        print(f"    Period {pid} [{period_name}]: {len(X_p):,} samples, "
              f"{len(u)} classes, {n_clients} clients")

    print(f"  Temporal split complete ✅")
    return result


def get_drift_schedule(n_rounds: int, n_periods: int) -> List[int]:
    """
    Assign each FL round to a temporal period.

    Distributes rounds roughly equally across periods.
    E.g. 10 rounds, 3 periods → [1,1,1,1,2,2,2,3,3,3]
    """
    rounds_per_period = n_rounds // n_periods
    schedule = []
    for pid in range(1, n_periods + 1):
        count = rounds_per_period if pid < n_periods else n_rounds - len(schedule)
        schedule.extend([pid] * count)
    return schedule
