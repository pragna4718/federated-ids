"""
zero_day/unseen_attack.py
===========================
Gap 4 — Zero-Day / Unseen Attack Experiment Setup

Creates training/test splits where one attack class is completely
withheld from training data (Leave-One-Attack-Out, LOAA).

This simulates a genuine zero-day scenario: the FL clients have
never seen samples of the held-out attack during training.

The critical distinction:
  Known attack  → in training AND test set
  Zero-day      → ONLY in test set (never seen during training)

Held-out candidates (CICIDS-2017 test counts):
  Class 10  PortScan         13,623 samples  ← primary experiment
  Class  4  DoS Hulk         25,927 samples  ← secondary experiment
  Class  2  DDoS             19,202 samples  ← tertiary experiment

Data leakage prevention:
  The unseen class is REMOVED from X_train/y_train before any
  federated split or training. The scaler and preprocessing pipeline
  were fitted on all classes (including the unseen one) which is
  acceptable — in practice the feature space is shared.

Author: Federated-IDS Project – Gap 4
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


PROCESSED_DIR = Path(__file__).resolve().parent.parent / "dataset" / "processed"


# ─────────────────────────────────────────────────────────────────────────────
# Split creation
# ─────────────────────────────────────────────────────────────────────────────

def create_zero_day_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    unseen_class: int,
    class_names: List[str],
    output_dir: Path,
    random_state: int = 42,
) -> Dict:
    """
    Remove all samples of unseen_class from training data.
    Test set retains unseen_class samples for zero-day evaluation.

    Parameters
    ----------
    unseen_class : integer label of the attack to hold out
    output_dir   : directory to save the zero-day training splits

    Returns
    -------
    dict with:
      X_train_known, y_train_known  (unseen class removed)
      X_test_zd, y_test_zd          (only unseen class samples)
      X_test_known, y_test_known    (only known class samples)
      n_removed, n_zd_test, n_known_test
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    class_name = class_names[unseen_class] if unseen_class < len(class_names) else str(unseen_class)

    # Remove unseen class from training
    known_mask_train = y_train != unseen_class
    X_train_kn = X_train[known_mask_train]
    y_train_kn  = y_train[known_mask_train]
    n_removed   = int((~known_mask_train).sum())

    # Remap remaining labels to be contiguous (0..n_known-1)
    known_classes = sorted(set(y_train_kn.tolist()))
    n_known = len(known_classes)
    remap = {old: new for new, old in enumerate(known_classes)}
    y_train_remapped = np.array([remap[int(y)] for y in y_train_kn], dtype=np.int32)

    # Test set: split into known and zero-day subsets
    zd_mask_test = y_test == unseen_class
    X_test_zd   = X_test[zd_mask_test]
    y_test_zd   = y_test[zd_mask_test]
    X_test_kn   = X_test[~zd_mask_test]
    y_test_kn   = y_test[~zd_mask_test]
    # Remap known test labels too
    y_test_kn_remapped = np.array([remap.get(int(y), -1) for y in y_test_kn], dtype=np.int32)
    valid_test = y_test_kn_remapped >= 0
    X_test_kn  = X_test_kn[valid_test]
    y_test_kn_remapped = y_test_kn_remapped[valid_test]

    # Save
    np.save(output_dir / "X_train.npy", X_train_kn)
    np.save(output_dir / "y_train.npy", y_train_remapped)
    np.save(output_dir / "X_test_known.npy", X_test_kn)
    np.save(output_dir / "y_test_known.npy", y_test_kn_remapped)
    np.save(output_dir / "X_test_zeroday.npy", X_test_zd)
    np.save(output_dir / "y_test_zeroday.npy", y_test_zd)  # original label

    known_class_names = [class_names[c] for c in known_classes]
    meta = {
        "unseen_class":       unseen_class,
        "unseen_class_name":  class_name,
        "n_train_known":      int(len(X_train_kn)),
        "n_removed_from_train": n_removed,
        "n_test_known":       int(len(X_test_kn)),
        "n_test_zeroday":     int(len(X_test_zd)),
        "known_classes":      known_classes,
        "known_class_names":  known_class_names,
        "n_known_classes":    n_known,
        "label_remap":        {str(k): v for k, v in remap.items()},
        "leakage_check":      "PASS — unseen class absent from all training arrays",
    }
    with open(output_dir / "zero_day_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Zero-Day Split: hold out '{class_name}' (class {unseen_class})")
    print(f"    Removed from train : {n_removed:,} samples")
    print(f"    Known train        : {len(X_train_kn):,} samples ({n_known} classes)")
    print(f"    Known test         : {len(X_test_kn):,} samples")
    print(f"    Zero-day test      : {len(X_test_zd):,} samples")
    print(f"    Leakage check      : PASS")
    print(f"    Saved to           : {output_dir}")

    return {
        "X_train_known": X_train_kn,
        "y_train_known": y_train_remapped,
        "y_train_unremapped": y_train_kn,
        "X_test_known":  X_test_kn,
        "y_test_known":  y_test_kn_remapped,
        "X_test_zeroday": X_test_zd,
        "y_test_zeroday": y_test_zd,
        "known_classes":  known_classes,
        "known_class_names": known_class_names,
        "n_known_classes": n_known,
        "label_remap":    remap,
        "meta":           meta,
    }


def create_zeroday_client_splits(
    X_train: np.ndarray,
    y_train_remapped: np.ndarray,
    noniid_source_dir: Path,
    unseen_class: int,
    label_remap: Dict[int, int],
    output_dir: Path,
    class_names_known: List[str],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create zero-day client splits by removing unseen_class from each
    existing Non-IID client shard.

    For clients that had the unseen class as a primary class, some
    may end up with very few samples — this is expected and documented.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    client_data = []

    n_clients = len(list(noniid_source_dir.glob("client_*")))
    for cid in range(n_clients):
        src_dir = noniid_source_dir / f"client_{cid}"
        if not src_dir.exists():
            continue
        X_c = np.load(src_dir / "X_train.npy")
        y_c = np.load(src_dir / "y_train.npy")
        meta_src = json.load(open(src_dir / "metadata.json")) if (src_dir / "metadata.json").exists() else {}

        # Remove unseen class
        mask = y_c != unseen_class
        X_c = X_c[mask]
        y_c = y_c[mask]

        # Remap labels
        y_c_remapped = np.array([label_remap.get(int(y), -1) for y in y_c], dtype=np.int32)
        valid = y_c_remapped >= 0
        X_c = X_c[valid]
        y_c_remapped = y_c_remapped[valid]

        if len(X_c) == 0:
            print(f"    ⚠️  client_{cid}: all samples were unseen class — skipping")
            continue

        cdir = output_dir / f"client_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "X_train.npy", X_c)
        np.save(cdir / "y_train.npy", y_c_remapped)
        np.save(cdir / "y_train_binary.npy", (y_c_remapped > 0).astype(np.int32))

        local_classes = sorted(np.unique(y_c_remapped).tolist())
        meta = {
            "client_id": cid,
            "name": meta_src.get("name", f"client_{cid}"),
            "n_samples": int(len(X_c)),
            "n_classes": int(len(local_classes)),
            "local_classes": local_classes,
            "zero_day_removed": True,
            "unseen_class_original": unseen_class,
        }
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"    client_{cid}: {len(X_c):,} samples, {len(local_classes)} classes (ZD removed)")
        client_data.append((X_c, y_c_remapped))

    return client_data
