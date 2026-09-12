"""
pipeline_utils.py
=================
Helper utilities for the CICIDS-2017 preprocessing pipeline.

These functions are imported by preprocess.py and must be used
identically for centralized and federated experiments to ensure
consistent preprocessing.

Author: Federated-IDS Project – Phase 5
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------

# Mapping from source filename → human-readable day name
FILE_DAY_MAP = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Monday",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tuesday",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wednesday",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thursday_AM",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thursday_PM",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Friday_AM",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Friday_PM_DDoS",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Friday_PM_PortScan",
}


def load_raw_data(raw_dir: str) -> pd.DataFrame:
    """
    Load all CICIDS-2017 CSV files from `raw_dir` and concatenate them.

    Steps:
      - Read each CSV with low_memory=False (mixed types in CIC files).
      - Strip leading/trailing whitespace from ALL column names.
      - Add a `source_file` column for provenance tracking.
      - Concatenate all files into a single DataFrame.

    Parameters
    ----------
    raw_dir : str
        Path to the directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with a `source_file` column appended.
    """
    raw_path = Path(raw_dir)
    csv_files = sorted(raw_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames = []
    for fpath in csv_files:
        logger.info(f"  Loading {fpath.name} ...")
        df = pd.read_csv(fpath, low_memory=False, encoding="utf-8", encoding_errors="replace")
        # Strip whitespace from column names (CIC files have leading spaces)
        df.columns = [c.strip() for c in df.columns]
        # Tag each row with its source file / day
        day_name = FILE_DAY_MAP.get(fpath.name, fpath.stem)
        df["source_file"] = day_name
        frames.append(df)
        logger.info(f"    → {len(df):,} rows, {df.shape[1]} cols")

    combined = pd.concat(frames, ignore_index=True)
    logger.info(f"  Combined dataset: {len(combined):,} rows, {combined.shape[1]} columns")
    return combined


# ---------------------------------------------------------------------------
# 2. COLUMN CLEANUP
# ---------------------------------------------------------------------------


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known column issues in the CICIDS-2017 dataset.

    Issues fixed:
      - 'Fwd Header Length' appears twice; keep the first, rename the second
        to 'Fwd Header Length.1' then drop it.
      - Strip any remaining whitespace from column names (redundant safety net).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned, deduplicated column names.
    """
    # Strip whitespace (safety net in case load_raw_data missed any)
    df.columns = [c.strip() for c in df.columns]

    # Handle duplicate column names by making them unique
    seen: Dict[str, int] = {}
    new_cols = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}.{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    df.columns = new_cols

    # Drop the duplicate Fwd Header Length column if present
    dup_cols = [c for c in df.columns if c.endswith(".1") or c.endswith(".2")]
    if dup_cols:
        logger.info(f"  Dropping duplicate columns: {dup_cols}")
        df = df.drop(columns=dup_cols)

    return df


# ---------------------------------------------------------------------------
# 3. DUPLICATE REMOVAL
# ---------------------------------------------------------------------------


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove fully duplicated rows from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    (pd.DataFrame, int)
        Cleaned DataFrame and the number of rows dropped.
    """
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    logger.info(f"  Removed {dropped:,} duplicate rows ({dropped / before * 100:.2f}%)")
    return df, dropped


# ---------------------------------------------------------------------------
# 4. MISSING & INFINITY VALUE HANDLING
# ---------------------------------------------------------------------------


def handle_missing_and_inf(
    df: pd.DataFrame, numeric_cols: List[str]
) -> Tuple[pd.DataFrame, Dict]:
    """
    Handle infinite and missing values in numeric columns.

    Strategy:
      1. Replace np.inf and -np.inf with np.nan.
      2. Impute remaining NaN with the column MEDIAN (robust to outliers).

    Median imputation is preferred over mean for network traffic features
    because many distributions are heavily skewed (e.g., packet sizes).

    Parameters
    ----------
    df : pd.DataFrame
    numeric_cols : List[str]
        Column names to process.

    Returns
    -------
    (pd.DataFrame, dict)
        Cleaned DataFrame and a report dict with counts of inf/NaN fixed.
    """
    report = {}

    # Step 4a: Replace inf/-inf with NaN
    inf_mask = np.isinf(df[numeric_cols].values)
    inf_count = int(inf_mask.sum())
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    logger.info(f"  Replaced {inf_count:,} ±Inf values with NaN")
    report["inf_replaced"] = inf_count

    # Step 4b: Count remaining NaN per column
    nan_counts = df[numeric_cols].isna().sum()
    total_nan = int(nan_counts.sum())
    logger.info(f"  Total NaN values before imputation: {total_nan:,}")
    report["nan_before_imputation"] = total_nan

    # Step 4c: Median imputation
    medians = df[numeric_cols].median()
    df[numeric_cols] = df[numeric_cols].fillna(medians)

    # Step 4d: Verify no NaN remain
    remaining_nan = int(df[numeric_cols].isna().sum().sum())
    logger.info(f"  NaN remaining after imputation: {remaining_nan}")
    report["nan_after_imputation"] = remaining_nan
    report["medians_used"] = medians.to_dict()

    return df, report


# ---------------------------------------------------------------------------
# 5. CATEGORICAL ENCODING
# ---------------------------------------------------------------------------


def encode_labels(df: pd.DataFrame, label_col: str = "Label") -> Tuple[pd.DataFrame, Dict, List[str]]:
    """
    Encode the categorical Label column into integers.

    Two encodings are produced:
      - `label_encoded`  : integer encoding of all classes (multi-class)
      - `label_binary`   : 0 = BENIGN, 1 = ATTACK (binary)

    The original `Label` column is preserved for traceability.

    Parameters
    ----------
    df : pd.DataFrame
    label_col : str
        Name of the label column (default: 'Label').

    Returns
    -------
    (pd.DataFrame, dict, list)
        DataFrame with two new columns, the label→int mapping dict,
        and the ordered list of class names.
    """
    # Normalize label strings: strip whitespace, collapse variant spellings
    df[label_col] = df[label_col].str.strip()

    # Fit label encoder on the full dataset so encoding is consistent
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df[label_col])

    # Binary: 0 = BENIGN, 1 = anything else
    df["label_binary"] = (df[label_col] != "BENIGN").astype(int)

    class_names = list(le.classes_)
    label_mapping = {name: int(idx) for idx, name in enumerate(le.classes_)}

    logger.info(f"  Found {len(class_names)} classes: {class_names}")
    dist = df["label_encoded"].value_counts().sort_index()
    for idx, count in dist.items():
        cname = class_names[idx]
        pct = count / len(df) * 100
        logger.info(f"    [{idx:2d}] {cname:<45s} {count:>10,}  ({pct:.2f}%)")

    return df, label_mapping, class_names


# ---------------------------------------------------------------------------
# 6. TRAIN / VAL / TEST SPLIT
# ---------------------------------------------------------------------------


def split_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, ...]:
    """
    Stratified train / validation / test split.

    Split proportions (defaults): 70% train, 15% val, 15% test.
    Stratification is done on `label_encoded` to preserve class distribution
    across all three splits.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : List[str]
    val_size : float
    test_size : float
    random_state : int

    Returns
    -------
    Tuple of (X_train, X_val, X_test, y_train, y_val, y_test,
              y_train_binary, y_val_binary, y_test_binary)
    """
    X = df[feature_cols].values.astype(np.float32)
    y = df["label_encoded"].values.astype(np.int32)
    y_bin = df["label_binary"].values.astype(np.int32)

    # First split off test set
    test_ratio = test_size
    X_temp, X_test, y_temp, y_test, yb_temp, yb_test = train_test_split(
        X, y, y_bin, test_size=test_ratio, random_state=random_state, stratify=y
    )

    # Then split val from remaining
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val, yb_train, yb_val = train_test_split(
        X_temp, y_temp, yb_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
    )

    logger.info(
        f"  Split sizes → Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, yb_train, yb_val, yb_test


# ---------------------------------------------------------------------------
# 7. FEATURE SCALING
# ---------------------------------------------------------------------------


def fit_and_scale(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    scaler_path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a RobustScaler on training data and transform all splits.

    RobustScaler is chosen because network traffic features contain many
    extreme outliers (e.g., burst flows with enormous byte counts).
    It uses the median and IQR rather than mean and variance, making it
    far more resistant to outliers than StandardScaler or MinMaxScaler.

    IMPORTANT: The scaler is fitted ONLY on X_train to prevent data leakage.
    The same fitted scaler is then applied to val and test sets.

    Parameters
    ----------
    X_train, X_val, X_test : np.ndarray
    scaler_path : str
        File path to save the fitted scaler (joblib pickle).

    Returns
    -------
    (X_train_scaled, X_val_scaled, X_test_scaled)
    """
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # Persist scaler for reuse in experiments
    joblib.dump(scaler, scaler_path)
    logger.info(f"  RobustScaler fitted and saved → {scaler_path}")

    return X_train_scaled, X_val_scaled, X_test_scaled


# ---------------------------------------------------------------------------
# 8. CLASS WEIGHTS
# ---------------------------------------------------------------------------


def compute_weights(y_train: np.ndarray, class_names: List[str]) -> Dict[int, float]:
    """
    Compute balanced class weights to address class imbalance.

    Uses sklearn's `compute_class_weight('balanced', ...)` which sets
    weight = n_samples / (n_classes * n_samples_for_class).

    These weights can be passed directly to:
      - PyTorch CrossEntropyLoss(weight=...)
      - sklearn estimators via class_weight parameter

    Parameters
    ----------
    y_train : np.ndarray
        Integer-encoded training labels.
    class_names : List[str]
        Ordered list of class names (index → name).

    Returns
    -------
    dict
        {class_index: weight} as a Python dict (JSON-serializable).
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

    logger.info("  Class weights (balanced):")
    for cls_idx, w in weight_dict.items():
        cname = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
        logger.info(f"    [{cls_idx:2d}] {cname:<45s} weight={w:.4f}")

    return weight_dict


# ---------------------------------------------------------------------------
# 9. FEDERATED CLIENT PARTITIONING
# ---------------------------------------------------------------------------


def partition_iid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    y_train_binary: np.ndarray,
    n_clients: int,
    output_dir: str,
    random_state: int = 42,
) -> None:
    """
    IID (Independent and Identically Distributed) federated partitioning.

    Strategy:
      - Shuffle the training set.
      - Divide into N equal-sized shards.
      - Each client gets a random, representative sample of ALL classes.

    This simulates ideal federated learning where each client's data
    distribution mirrors the global distribution.

    Parameters
    ----------
    X_train, y_train, y_train_binary : np.ndarray
    n_clients : int
    output_dir : str
        Root directory for IID client shards.
    random_state : int
    """
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X_train))
    shards = np.array_split(indices, n_clients)

    for client_id, shard_idx in enumerate(shards):
        client_dir = Path(output_dir) / f"client_{client_id}"
        client_dir.mkdir(parents=True, exist_ok=True)

        np.save(client_dir / "X_train.npy", X_train[shard_idx])
        np.save(client_dir / "y_train.npy", y_train[shard_idx])
        np.save(client_dir / "y_train_binary.npy", y_train_binary[shard_idx])

        class_dist = dict(zip(*np.unique(y_train[shard_idx], return_counts=True)))
        logger.info(
            f"    IID client_{client_id}: {len(shard_idx):,} samples, "
            f"{len(class_dist)} classes"
        )

    logger.info(f"  IID partitioning complete → {output_dir}")


def partition_non_iid(
    df_train: pd.DataFrame,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    y_train_binary: np.ndarray,
    feature_cols: List[str],
    output_dir: str,
) -> None:
    """
    Non-IID federated partitioning (heterogeneous / realistic).

    Strategy:
      - Each client receives data from a specific source day/file.
      - This simulates real-world federated setups where different
        organisations capture different traffic types at different times.
      - Monday is BENIGN-only, other days mix attack types.

    The train-set index is aligned with df_train to map rows back to
    their source_file label.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training subset of the original DataFrame (with source_file col).
    X_train_scaled, y_train, y_train_binary : np.ndarray
    feature_cols : List[str]
    output_dir : str
    """
    source_files = df_train["source_file"].values
    unique_days = np.unique(source_files)

    logger.info(f"  Non-IID: splitting by source day ({len(unique_days)} clients)")

    for client_id, day in enumerate(unique_days):
        mask = source_files == day
        client_dir = Path(output_dir) / f"client_{client_id}"
        client_dir.mkdir(parents=True, exist_ok=True)

        np.save(client_dir / "X_train.npy", X_train_scaled[mask])
        np.save(client_dir / "y_train.npy", y_train[mask])
        np.save(client_dir / "y_train_binary.npy", y_train_binary[mask])

        # Save metadata for this client
        client_meta = {
            "client_id": client_id,
            "source_day": day,
            "n_samples": int(mask.sum()),
            "class_distribution": {
                int(k): int(v)
                for k, v in zip(*np.unique(y_train[mask], return_counts=True))
            },
        }
        with open(client_dir / "metadata.json", "w") as f:
            json.dump(client_meta, f, indent=2)

        logger.info(
            f"    Non-IID client_{client_id} [{day}]: {mask.sum():,} samples, "
            f"{len(np.unique(y_train[mask]))} classes"
        )

    logger.info(f"  Non-IID partitioning complete → {output_dir}")


# ---------------------------------------------------------------------------
# 10. SAVE / LOAD UTILITIES
# ---------------------------------------------------------------------------


def save_arrays(output_dir: str, splits: Dict[str, np.ndarray]) -> None:
    """
    Save a dict of {filename_stem: ndarray} as .npy files.

    Parameters
    ----------
    output_dir : str
    splits : Dict[str, np.ndarray]
        e.g. {'X_train': array, 'y_train': array, ...}
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in splits.items():
        path = out / f"{name}.npy"
        np.save(path, arr)
        logger.info(f"  Saved {path.name}: shape={arr.shape}, dtype={arr.dtype}")


def save_json(data: dict, path: str) -> None:
    """Save a dict as a pretty-printed JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"  Saved {Path(path).name}")


def load_processed(processed_dir: str) -> Dict[str, np.ndarray]:
    """
    Load all processed .npy arrays from a processed directory.

    This utility ensures experiments load data identically.

    Parameters
    ----------
    processed_dir : str

    Returns
    -------
    dict
        {stem_name: ndarray} for every .npy file found.
    """
    arrays = {}
    for npy_file in sorted(Path(processed_dir).glob("*.npy")):
        arrays[npy_file.stem] = np.load(npy_file)
    return arrays


def load_scaler(scaler_path: str) -> RobustScaler:
    """Load a previously fitted RobustScaler from disk."""
    return joblib.load(scaler_path)
