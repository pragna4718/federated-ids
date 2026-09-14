"""
experiments/phase6_create_noniid.py
====================================
Phase 6 — Non-IID Client Dataset Creation

Creates 5 synthetic "organisation" clients from the CICIDS-2017 training set,
each with a distinct traffic distribution that reflects a real-world deployment
scenario. This non-IID setup is the core research contribution of the FL-IDS
experiment: it tests whether federated learning can generalise across clients
with fundamentally different local data distributions.

Client Profiles
---------------
  Client 0 — ISP / Cloud Provider
    DoS-heavy: DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest + BENIGN

  Client 1 — Enterprise IT (Credential / Bot attacks)
    BruteForce-heavy: FTP-Patator, SSH-Patator, Bot + BENIGN

  Client 2 — Web-facing Company
    Web-attack-heavy: Web Attack (BF/XSS/SQLi), PortScan + BENIGN

  Client 3 — Financial / Critical Infrastructure
    Volumetric + APT: DDoS, Heartbleed, Infiltration + BENIGN

  Client 4 — Balanced Monitoring Node
    All classes proportionally (simulates a well-resourced SOC)

Methodology
-----------
  Each client gets:
    - ALL samples of its "primary" attack classes (to ensure minority classes
      are not split too thin across clients).
    - A proportional share of BENIGN traffic (capped at 2× the attack volume
      to prevent BENIGN from overwhelming minority classes).
    - Any leftover samples go to Client 4 (balanced observer).

Output
------
  dataset/processed/federated/research_noniid/
    client_{0..4}/
      X_train.npy
      y_train.npy
      y_train_binary.npy
      metadata.json

Usage
-----
  python experiments/phase6_create_noniid.py

Author: Federated-IDS Project – Phase 6
"""

import json
import sys
from pathlib import Path

import numpy as np

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "dataset" / "processed"
OUT_DIR        = PROCESSED_DIR / "federated" / "research_noniid"

# ── Client attack-class assignments ──────────────────────────────────────────
# Values are label_encoded integers from label_mapping.json:
#   0=BENIGN, 1=Bot, 2=DDoS, 3=DoS GoldenEye, 4=DoS Hulk, 5=DoS Slowhttptest,
#   6=DoS slowloris, 7=FTP-Patator, 8=Heartbleed, 9=Infiltration, 10=PortScan,
#   11=SSH-Patator, 12=Web Attack-BF, 13=Web Attack-SQLi, 14=Web Attack-XSS

CLIENT_PROFILES = {
    0: {
        "name": "ISP_CloudProvider",
        "description": "DoS-heavy: volumetric attack traffic from ISP perspective",
        "primary_classes": [3, 4, 5, 6],   # DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS slowloris
        "benign_multiplier": 2.0,           # 2× attack samples of BENIGN added
    },
    1: {
        "name": "Enterprise_IT",
        "description": "BruteForce/Bot-heavy: credential abuse and automated threats",
        "primary_classes": [1, 7, 11],      # Bot, FTP-Patator, SSH-Patator
        "benign_multiplier": 3.0,
    },
    2: {
        "name": "WebFacing_Company",
        "description": "Web-attack/PortScan-heavy: perimeter-exposed organisation",
        "primary_classes": [10, 12, 13, 14],  # PortScan, Web Attack BF/SQLi/XSS
        "benign_multiplier": 2.0,
    },
    3: {
        "name": "Financial_CriticalInfra",
        "description": "DDoS + APT-style: volumetric and stealthy attacks",
        "primary_classes": [2, 8, 9],       # DDoS, Heartbleed, Infiltration
        "benign_multiplier": 2.0,
    },
    4: {
        "name": "Balanced_SOC",
        "description": "Balanced monitoring node: all classes proportionally",
        "primary_classes": [],              # Will receive remaining samples
        "benign_multiplier": 1.0,
    },
}

BENIGN_CLASS = 0
RANDOM_STATE = 42


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  Phase 6 — Non-IID Client Dataset Creation")
    print("=" * 62)

    # ── Load train data ───────────────────────────────────────────────────────
    print("\nLoading training data ...")
    X = np.load(PROCESSED_DIR / "X_train.npy")
    y = np.load(PROCESSED_DIR / "y_train.npy")
    y_bin = np.load(PROCESSED_DIR / "y_train_binary.npy")

    lm: dict = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    class_names = list(lm.keys())
    n_total = len(X)
    print(f"  Loaded {n_total:,} training samples, {len(class_names)} classes")

    # ── Build per-class index pools ───────────────────────────────────────────
    # Reserve 30% of every class for client_4 (balanced observer)
    BALANCED_RESERVE = 0.30
    class_indices: dict[int, np.ndarray] = {}   # pool for clients 0-3
    client4_pool:  list[int] = []                # reserved for client 4

    for cls in range(len(class_names)):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_reserve = max(1, int(len(idx) * BALANCED_RESERVE))
        client4_pool.extend(idx[:n_reserve].tolist())
        class_indices[cls] = idx[n_reserve:]     # remainder for clients 0-3

    benign_pool = list(class_indices[BENIGN_CLASS])

    # ── Assign samples to clients 0–3 ────────────────────────────────────────
    all_assigned: set[int] = set()
    client_data: dict[int, dict] = {}

    for cid, profile in CLIENT_PROFILES.items():
        if cid == 4:
            continue  # balanced client handled last

        attack_idx_list = []
        for cls in profile["primary_classes"]:
            pool = class_indices[cls]
            attack_idx_list.append(pool)
            all_assigned.update(pool.tolist())

        attack_idx = np.concatenate(attack_idx_list) if attack_idx_list else np.array([], dtype=int)
        n_attack = len(attack_idx)

        # Add BENIGN proportionally
        n_benign = min(int(n_attack * profile["benign_multiplier"]), len(benign_pool))
        benign_idx = np.array(benign_pool[:n_benign])
        benign_pool = benign_pool[n_benign:]          # consume from pool
        all_assigned.update(benign_idx.tolist())

        combined = np.concatenate([attack_idx, benign_idx])
        rng.shuffle(combined)

        client_data[cid] = {
            "indices": combined,
            "profile": profile,
        }
        print(f"\n  Client {cid} [{profile['name']}]")
        print(f"    Attack samples : {n_attack:,}")
        print(f"    BENIGN samples : {n_benign:,}")
        print(f"    Total          : {len(combined):,}")
        classes_present = np.unique(y[combined])
        for c in classes_present:
            cnt = int((y[combined] == c).sum())
            print(f"      [{c:2d}] {class_names[c]:<40s} {cnt:>8,}")

    # ── Client 4: pre-reserved 30% from every class + leftover BENIGN ─────────
    c4_extra_benign = np.array(benign_pool, dtype=int)  # unconsumed BENIGN
    remaining = np.concatenate([
        np.array(client4_pool, dtype=int),
        c4_extra_benign,
    ])
    rng.shuffle(remaining)
    client_data[4] = {
        "indices": remaining,
        "profile": CLIENT_PROFILES[4],
    }
    print(f"\n  Client 4 [{CLIENT_PROFILES[4]['name']}]")
    print(f"    Total (remaining): {len(remaining):,}")
    classes_present = np.unique(y[remaining])
    for c in classes_present:
        cnt = int((y[remaining] == c).sum())
        print(f"      [{c:2d}] {class_names[c]:<40s} {cnt:>8,}")

    # ── Save each client's shard ──────────────────────────────────────────────
    print("\nSaving client shards ...")
    for cid, data in client_data.items():
        idx  = data["indices"]
        prof = data["profile"]
        cdir = OUT_DIR / f"client_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)

        np.save(cdir / "X_train.npy",        X[idx])
        np.save(cdir / "y_train.npy",        y[idx])
        np.save(cdir / "y_train_binary.npy", y_bin[idx])

        # Per-class distribution for metadata
        cls_dist = {}
        for c in np.unique(y[idx]):
            cnt = int((y[idx] == c).sum())
            cls_dist[class_names[c]] = cnt

        meta = {
            "client_id":          cid,
            "name":               prof["name"],
            "description":        prof["description"],
            "primary_classes":    [class_names[c] for c in prof["primary_classes"]],
            "n_samples":          int(len(idx)),
            "class_distribution": cls_dist,
        }
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  ✅ client_{cid} → {len(idx):,} samples saved")

    # ── Final summary ─────────────────────────────────────────────────────────
    total_assigned = sum(len(d["indices"]) for d in client_data.values())
    print(f"\n{'─'*62}")
    print(f"  Total samples distributed : {total_assigned:,} / {n_total:,}")
    print(f"  Output directory          : {OUT_DIR}")
    print("=" * 62)
    print("  Phase 6 COMPLETE ✅")
    print("=" * 62)


if __name__ == "__main__":
    main()
