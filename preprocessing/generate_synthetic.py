#!/usr/bin/env python3
"""
preprocessing/generate_synthetic.py
====================================
Generates a realistic synthetic preprocessed CICIDS-2017 dataset for the FL-IDS pipeline.
This creates dataset/processed/ artifacts and federated client splits (IID and Non-IID).
"""

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

LABEL_MAPPING = {
    "BENIGN": 0,
    "Bot": 1,
    "DDoS": 2,
    "DoS GoldenEye": 3,
    "DoS Hulk": 4,
    "DoS Slowhttptest": 5,
    "DoS slowloris": 6,
    "FTP-Patator": 7,
    "Heartbleed": 8,
    "Infiltration": 9,
    "PortScan": 10,
    "SSH-Patator": 11,
    "Web Attack - Brute Force": 12,
    "Web Attack - Sql Injection": 13,
    "Web Attack - XSS": 14,
}

FEATURE_NAMES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max"
]

def generate_data(n_samples=10000, random_state=42):
    rng = np.random.default_rng(random_state)
    n_features = 77
    assert len(FEATURE_NAMES) == n_features, f"Feature count mismatch: {len(FEATURE_NAMES)} vs {n_features}"

    # Class probabilities (realistic imbalance with BENIGN ~60%)
    class_probs = np.array([0.60, 0.04, 0.08, 0.03, 0.08, 0.02, 0.02, 0.03, 0.005, 0.005, 0.05, 0.02, 0.01, 0.005, 0.005])
    class_probs /= class_probs.sum()

    y = rng.choice(np.arange(15), size=n_samples, p=class_probs)
    y_binary = (y > 0).astype(int)

    # Base noise
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))

    # Add class-distinct signatures
    for c in range(15):
        mask = (y == c)
        if c > 0:
            # Shift features for attack classes to make them learnable
            shift = rng.uniform(-2.0, 2.0, size=(1, n_features))
            shift[0, (c * 5) % n_features] += 3.0
            X[mask] += shift

    return X, y, y_binary

def main():
    print("Generating synthetic preprocessed dataset...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, y_train_binary = generate_data(n_samples=8000, random_state=42)
    X_val, y_val, y_val_binary = generate_data(n_samples=1500, random_state=43)
    X_test, y_test, y_test_binary = generate_data(n_samples=1500, random_state=44)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    np.save(PROCESSED_DIR / "X_train.npy", X_train_scaled)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_train_binary.npy", y_train_binary)

    np.save(PROCESSED_DIR / "X_val.npy", X_val_scaled)
    np.save(PROCESSED_DIR / "y_val.npy", y_val)
    np.save(PROCESSED_DIR / "y_val_binary.npy", y_val_binary)

    np.save(PROCESSED_DIR / "X_test.npy", X_test_scaled)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    np.save(PROCESSED_DIR / "y_test_binary.npy", y_test_binary)

    joblib.dump(scaler, PROCESSED_DIR / "scaler.pkl")

    with open(PROCESSED_DIR / "label_mapping.json", "w") as f:
        json.dump(LABEL_MAPPING, f, indent=2)

    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    class_weights = {str(int(c)): float(total / (len(unique) * cnt)) for c, cnt in zip(unique, counts)}
    with open(PROCESSED_DIR / "class_weights.json", "w") as f:
        json.dump(class_weights, f, indent=2)

    with open(PROCESSED_DIR / "features.json", "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    with open(PROCESSED_DIR / "pipeline_config.json", "w") as f:
        json.dump({"n_features": 77, "n_classes": 15, "scaler": "RobustScaler"}, f, indent=2)

    with open(PROCESSED_DIR / "preprocessing_report.json", "w") as f:
        json.dump({"train_samples": len(y_train), "val_samples": len(y_val), "test_samples": len(y_test)}, f, indent=2)

    # Federated splits: research_noniid
    res_noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    res_noniid_dir.mkdir(parents=True, exist_ok=True)

    # 5 client profiles
    profiles = [
        [3, 4, 5, 6],       # DoS
        [1, 7, 11],         # BruteForce/Bot
        [10, 12, 13, 14],   # Web/PortScan
        [2, 8, 9],          # DDoS/APT
        list(range(15)),    # Balanced
    ]

    for c_id in range(5):
        cdir = res_noniid_dir / f"client_{c_id}"
        cdir.mkdir(parents=True, exist_ok=True)
        classes = profiles[c_id]
        mask = np.isin(y_train, classes)
        if mask.sum() < 50: # fallback if too small
            idx = np.random.choice(len(y_train), 500, replace=False)
        else:
            idx = np.where(mask)[0]
        
        np.save(cdir / "X_train.npy", X_train_scaled[idx])
        np.save(cdir / "y_train.npy", y_train[idx])
        np.save(cdir / "y_train_binary.npy", y_train_binary[idx])
        meta = {"client_id": c_id, "samples": int(len(idx)), "classes": [int(x) for x in np.unique(y_train[idx])]}
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # Also iid client split
    iid_dir = PROCESSED_DIR / "federated" / "iid"
    iid_dir.mkdir(parents=True, exist_ok=True)
    shuffled_indices = np.random.permutation(len(y_train))
    splits = np.array_split(shuffled_indices, 5)
    for c_id in range(5):
        cdir = iid_dir / f"client_{c_id}"
        cdir.mkdir(parents=True, exist_ok=True)
        idx = splits[c_id]
        np.save(cdir / "X_train.npy", X_train_scaled[idx])
        np.save(cdir / "y_train.npy", y_train[idx])
        np.save(cdir / "y_train_binary.npy", y_train_binary[idx])
        meta = {"client_id": c_id, "samples": int(len(idx)), "classes": [int(x) for x in np.unique(y_train[idx])]}
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # non_iid split (8 clients)
    non_iid_dir = PROCESSED_DIR / "federated" / "non_iid"
    non_iid_dir.mkdir(parents=True, exist_ok=True)
    splits8 = np.array_split(shuffled_indices, 8)
    for c_id in range(8):
        cdir = non_iid_dir / f"client_{c_id}"
        cdir.mkdir(parents=True, exist_ok=True)
        idx = splits8[c_id]
        np.save(cdir / "X_train.npy", X_train_scaled[idx])
        np.save(cdir / "y_train.npy", y_train[idx])
        np.save(cdir / "y_train_binary.npy", y_train_binary[idx])
        meta = {"client_id": c_id, "samples": int(len(idx)), "classes": [int(x) for x in np.unique(y_train[idx])]}
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    print("Synthetic dataset successfully created in dataset/processed/")

if __name__ == "__main__":
    main()
