#!/usr/bin/env python3
"""
preprocess.py
=============
Phase 5 – Data Preprocessing Pipeline for the Federated IDS Project.

This script executes the full preprocessing pipeline on the CICIDS-2017
dataset. It is designed to be run once and produce a complete, documented
set of processed artifacts that are loaded identically by both centralized
and federated training scripts.

Usage
-----
    python preprocessing/preprocess.py [OPTIONS]

Options
-------
    --raw-dir       Path to raw CSV directory
                    (default: dataset/raw/MachineLearningCVE)
    --out-dir       Path to processed output directory
                    (default: dataset/processed)
    --n-iid-clients Number of IID federated clients  (default: 5)
    --val-size      Validation set fraction           (default: 0.15)
    --test-size     Test set fraction                 (default: 0.15)
    --random-state  Random seed for reproducibility   (default: 42)
    --use-smote     Apply SMOTE oversampling on training set (flag)
    --log-level     Logging level: DEBUG|INFO|WARNING  (default: INFO)

Pipeline Steps
--------------
  1. Load & merge all 8 CICIDS-2017 CSV files
  2. Clean column names (strip whitespace, deduplicate)
  3. Remove fully duplicated rows
  4. Handle Inf/NaN (replace inf → NaN, median imputation)
  5. Encode labels (multi-class integer + binary)
  6. Stratified train/val/test split (70/15/15)
  7. Feature scaling with RobustScaler (fit on train only)
  8. Compute class weights for imbalance handling
  9. Federated partitioning (IID + Non-IID)
 10. Save all artifacts + preprocessing report

Output
------
    dataset/processed/
        X_train.npy, y_train.npy, y_train_binary.npy
        X_val.npy,   y_val.npy,   y_val_binary.npy
        X_test.npy,  y_test.npy,  y_test_binary.npy
        scaler.pkl
        label_mapping.json
        class_weights.json
        features.json
        pipeline_config.json
        preprocessing_report.json
        federated/
            iid/client_{0..4}/
            non_iid/client_{0..7}/

Author: Federated-IDS Project – Phase 5
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the project root is importable regardless of cwd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline_utils import (
    clean_columns,
    compute_weights,
    encode_labels,
    fit_and_scale,
    handle_missing_and_inf,
    load_raw_data,
    partition_iid,
    partition_non_iid,
    remove_duplicates,
    save_arrays,
    save_json,
    split_data,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def setup_logging(level: str = "INFO") -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CICIDS-2017 Preprocessing Pipeline – Federated IDS Phase 5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--raw-dir",
        default=str(PROJECT_ROOT / "dataset" / "raw" / "MachineLearningCVE"),
        help="Directory containing raw CSV files.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "dataset" / "processed"),
        help="Output directory for processed data.",
    )
    parser.add_argument(
        "--n-iid-clients", type=int, default=5, help="Number of IID federated clients."
    )
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation set fraction.")
    parser.add_argument("--test-size", type=float, default=0.15, help="Test set fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--use-smote",
        action="store_true",
        help="Apply SMOTE oversampling on training set (requires imbalanced-learn).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    pipeline_start = time.time()
    run_ts = datetime.now(timezone.utc).isoformat()

    logger.info("=" * 70)
    logger.info("  Federated-IDS  –  Phase 5: Data Preprocessing")
    logger.info(f"  Run timestamp : {run_ts}")
    logger.info(f"  Raw data      : {args.raw_dir}")
    logger.info(f"  Output dir    : {args.out_dir}")
    logger.info(f"  Random seed   : {args.random_state}")
    logger.info("=" * 70)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "run_timestamp": run_ts,
        "raw_dir": str(args.raw_dir),
        "out_dir": str(args.out_dir),
        "random_state": args.random_state,
        "steps": {},
    }

    # -----------------------------------------------------------------------
    # STEP 1 – Load & merge raw CSV files
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 1 — Loading raw CSV files")
    t0 = time.time()
    df = load_raw_data(args.raw_dir)
    report["steps"]["1_load"] = {
        "rows_loaded": len(df),
        "columns_loaded": df.shape[1],
        "elapsed_s": round(time.time() - t0, 2),
    }

    # -----------------------------------------------------------------------
    # STEP 2 – Column cleanup
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 2 — Cleaning column names")
    df = clean_columns(df)
    logger.info(f"  Columns after cleanup: {df.shape[1]}")
    report["steps"]["2_column_cleanup"] = {"columns_after": df.shape[1]}

    # Identify columns: separate feature cols from meta/label cols
    non_feature_cols = {"Label", "source_file", "label_encoded", "label_binary"}
    # Also exclude any duplicate artifacts
    feature_cols = [c for c in df.columns if c not in non_feature_cols]
    logger.info(f"  Feature columns identified: {len(feature_cols)}")

    # -----------------------------------------------------------------------
    # STEP 3 – Duplicate removal
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 3 — Removing duplicate rows")
    df, n_dupes = remove_duplicates(df)
    report["steps"]["3_deduplication"] = {
        "duplicates_removed": n_dupes,
        "rows_after": len(df),
    }

    # -----------------------------------------------------------------------
    # STEP 4 – Missing & infinity value handling
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 4 — Handling missing and infinity values")
    # Only process numeric feature columns (exclude Label, source_file)
    numeric_feat_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    df, nan_report = handle_missing_and_inf(df, numeric_feat_cols)

    # Update feature_cols to only include numeric ones
    feature_cols = numeric_feat_cols
    report["steps"]["4_missing_inf"] = nan_report
    report["steps"]["4_missing_inf"]["numeric_features"] = len(feature_cols)

    # -----------------------------------------------------------------------
    # STEP 5 – Label encoding
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 5 — Encoding labels")
    df, label_mapping, class_names = encode_labels(df, label_col="Label")

    label_distribution = {
        class_names[int(k)]: int(v)
        for k, v in zip(*np.unique(df["label_encoded"].values, return_counts=True))
    }
    report["steps"]["5_label_encoding"] = {
        "n_classes": len(class_names),
        "class_names": class_names,
        "label_distribution": label_distribution,
    }

    # Save label mapping
    save_json(label_mapping, str(out_dir / "label_mapping.json"))

    # -----------------------------------------------------------------------
    # STEP 6 – Train / Val / Test split (before scaling to avoid leakage)
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 6 — Stratified train/val/test split")
    (
        X_train_raw,
        X_val_raw,
        X_test_raw,
        y_train,
        y_val,
        y_test,
        y_train_bin,
        y_val_bin,
        y_test_bin,
    ) = split_data(
        df,
        feature_cols=feature_cols,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    report["steps"]["6_split"] = {
        "train": len(X_train_raw),
        "val": len(X_val_raw),
        "test": len(X_test_raw),
        "val_fraction": args.val_size,
        "test_fraction": args.test_size,
        "stratified_on": "label_encoded",
    }

    # Keep df_train for non-IID partitioning (needs source_file column)
    # We need the original indices of the train set
    # Re-do the split on df to get train indices
    from sklearn.model_selection import train_test_split as tts

    idx_all = np.arange(len(df))
    idx_temp, idx_test = tts(
        idx_all,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["label_encoded"].values,
    )
    val_ratio = args.val_size / (1.0 - args.test_size)
    idx_train, idx_val = tts(
        idx_temp,
        test_size=val_ratio,
        random_state=args.random_state,
        stratify=df["label_encoded"].values[idx_temp],
    )
    df_train = df.iloc[idx_train].reset_index(drop=True)

    # -----------------------------------------------------------------------
    # STEP 7 – Feature scaling (fit on train, apply to all)
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 7 — Feature scaling (RobustScaler, fit on train only)")
    scaler_path = str(out_dir / "scaler.pkl")
    X_train, X_val, X_test = fit_and_scale(X_train_raw, X_val_raw, X_test_raw, scaler_path)
    report["steps"]["7_scaling"] = {
        "scaler": "RobustScaler",
        "fit_on": "train_only",
        "scaler_path": scaler_path,
        "X_train_shape": list(X_train.shape),
        "X_val_shape": list(X_val.shape),
        "X_test_shape": list(X_test.shape),
    }

    # -----------------------------------------------------------------------
    # STEP 7b – Optional SMOTE on training set
    # -----------------------------------------------------------------------
    if args.use_smote:
        logger.info("")
        logger.info("STEP 7b — Applying SMOTE oversampling to training set")
        try:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=args.random_state, n_jobs=-1)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            # Recompute binary labels after SMOTE (BENIGN = class index of 'BENIGN')
            benign_idx = label_mapping.get("BENIGN", 0)
            y_train_bin = (y_train != benign_idx).astype(np.int32)
            logger.info(f"  SMOTE complete. New train size: {len(X_train):,}")
            report["steps"]["7b_smote"] = {
                "applied": True,
                "train_size_after": len(X_train),
            }
        except ImportError:
            logger.warning("  imbalanced-learn not installed. Skipping SMOTE.")
            report["steps"]["7b_smote"] = {"applied": False, "reason": "imbalanced-learn not installed"}
    else:
        report["steps"]["7b_smote"] = {"applied": False, "reason": "--use-smote not specified"}

    # -----------------------------------------------------------------------
    # STEP 8 – Class imbalance weights
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 8 — Computing class weights for imbalance handling")
    class_weights = compute_weights(y_train, class_names)
    save_json(class_weights, str(out_dir / "class_weights.json"))
    report["steps"]["8_class_weights"] = {
        "method": "sklearn compute_class_weight(balanced)",
        "weights": class_weights,
    }

    # -----------------------------------------------------------------------
    # Save main split arrays
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("Saving main split arrays")
    save_arrays(
        str(out_dir),
        {
            "X_train": X_train,
            "y_train": y_train,
            "y_train_binary": y_train_bin,
            "X_val": X_val,
            "y_val": y_val,
            "y_val_binary": y_val_bin,
            "X_test": X_test,
            "y_test": y_test,
            "y_test_binary": y_test_bin,
        },
    )

    # -----------------------------------------------------------------------
    # STEP 9 – Federated client partitioning
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 9 — Federated client partitioning")

    # 9a: IID partitioning
    iid_dir = str(out_dir / "federated" / "iid")
    logger.info(f"  IID partitioning into {args.n_iid_clients} clients")
    partition_iid(
        X_train,
        y_train,
        y_train_bin,
        n_clients=args.n_iid_clients,
        output_dir=iid_dir,
        random_state=args.random_state,
    )

    # 9b: Non-IID partitioning (by source day)
    non_iid_dir = str(out_dir / "federated" / "non_iid")
    logger.info("  Non-IID partitioning by source day")
    partition_non_iid(
        df_train,
        X_train,
        y_train,
        y_train_bin,
        feature_cols=feature_cols,
        output_dir=non_iid_dir,
    )

    report["steps"]["9_federated"] = {
        "iid": {
            "n_clients": args.n_iid_clients,
            "output_dir": iid_dir,
        },
        "non_iid": {
            "strategy": "by_source_day",
            "output_dir": non_iid_dir,
        },
    }

    # -----------------------------------------------------------------------
    # STEP 10 – Save metadata artifacts
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("STEP 10 — Saving metadata artifacts")

    # Feature list
    save_json(feature_cols, str(out_dir / "features.json"))

    # Pipeline config (full reproducibility record)
    pipeline_config = {
        "description": "CICIDS-2017 preprocessing pipeline config – use this to reproduce results",
        "run_timestamp": run_ts,
        "raw_dir": str(args.raw_dir),
        "out_dir": str(args.out_dir),
        "scaler": "RobustScaler",
        "scaler_path": scaler_path,
        "label_mapping_path": str(out_dir / "label_mapping.json"),
        "class_weights_path": str(out_dir / "class_weights.json"),
        "features_path": str(out_dir / "features.json"),
        "n_features": len(feature_cols),
        "n_classes": len(class_names),
        "class_names": class_names,
        "split": {
            "train_fraction": round(1.0 - args.val_size - args.test_size, 4),
            "val_fraction": args.val_size,
            "test_fraction": args.test_size,
            "random_state": args.random_state,
            "stratified": True,
        },
        "federated": {
            "iid_n_clients": args.n_iid_clients,
            "non_iid_strategy": "by_source_day",
        },
        "smote_applied": args.use_smote,
        "imputation_strategy": "median",
        "inf_handling": "replace_with_nan_then_impute",
    }
    save_json(pipeline_config, str(out_dir / "pipeline_config.json"))

    # Full preprocessing report
    elapsed = round(time.time() - pipeline_start, 2)
    report["total_elapsed_s"] = elapsed
    report["status"] = "SUCCESS"
    save_json(report, str(out_dir / "preprocessing_report.json"))

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 70)
    logger.info("  PREPROCESSING COMPLETE")
    logger.info(f"  Total time        : {elapsed:.1f}s")
    logger.info(f"  Features          : {len(feature_cols)}")
    logger.info(f"  Classes           : {len(class_names)}")
    logger.info(f"  Train samples     : {len(X_train):,}")
    logger.info(f"  Val samples       : {len(X_val):,}")
    logger.info(f"  Test samples      : {len(X_test):,}")
    logger.info(f"  Output directory  : {out_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
