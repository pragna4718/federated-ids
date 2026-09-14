"""
clients/client_datasets.py
===========================
Dataset loader utilities for FL clients.

Provides consistent data loading for both IID and Non-IID client shards.
Used by fl_client.py and the simulation orchestrator.

Author: Federated-IDS Project – Phase 8
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def load_client_data(
    data_root: str,
    client_id: int,
    split: str = "train",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a client's dataset shard.

    Parameters
    ----------
    data_root : str
        Root directory of the federated split (e.g. dataset/processed/federated/research_noniid)
    client_id : int
        Client index (0-based)
    split : str
        'train' only (val/test are server-side)

    Returns
    -------
    (X, y_multi, y_binary) as numpy arrays
    """
    cdir = Path(data_root) / f"client_{client_id}"
    X      = np.load(cdir / f"X_{split}.npy")
    y      = np.load(cdir / f"y_{split}.npy")
    y_bin  = np.load(cdir / f"y_{split}_binary.npy")
    return X, y, y_bin


def load_client_metadata(data_root: str, client_id: int) -> Optional[Dict]:
    """Load metadata.json for a client if it exists."""
    meta_path = Path(data_root) / f"client_{client_id}" / "metadata.json"
    if meta_path.exists():
        return json.load(open(meta_path))
    return None


def summarise_client_distributions(data_root: str, n_clients: int,
                                    class_names: List[str]) -> None:
    """Print per-client class distribution summary."""
    print(f"\n{'─'*65}")
    print(f"  Non-IID Client Distribution Summary")
    print(f"{'─'*65}")
    for cid in range(n_clients):
        meta = load_client_metadata(data_root, cid)
        if meta:
            print(f"\n  Client {cid} — {meta['name']}")
            print(f"  {meta['description']}")
            print(f"  Total: {meta['n_samples']:,}")
            for cls_name, cnt in meta['class_distribution'].items():
                pct = cnt / meta['n_samples'] * 100
                bar = '█' * int(pct / 2)
                print(f"    {cls_name:<35s} {cnt:>8,}  ({pct:5.1f}%) {bar}")
