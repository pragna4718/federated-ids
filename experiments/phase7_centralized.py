"""
experiments/phase7_centralized.py
===================================
Phase 7 — Centralized Baseline IDS

Trains a conventional (non-federated) classifier on the full preprocessed
CICIDS-2017 training set and evaluates it on the held-out test set.

This baseline establishes the performance ceiling that Federated Learning
is benchmarked against in Phase 9.

Models trained:
  1. Random Forest (primary)        — fast, interpretable, state-of-the-art on tabular IDS
  2. Logistic Regression (optional) — linear baseline for comparison

Metrics reported:
  Accuracy, Precision, Recall, F1 (macro & weighted),
  False Positive Rate (FPR), False Negative Rate (FNR),
  Confusion Matrix, Training Time, Inference Time

Outputs saved to results/centralized/:
  random_forest_metrics.json
  random_forest_confusion_matrix.png
  logistic_regression_metrics.json   (if run)
  logistic_regression_cm.png         (if run)

Usage:
  python experiments/phase7_centralized.py
  python experiments/phase7_centralized.py --no-lr    # skip Logistic Regression

Author: Federated-IDS Project – Phase 7
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (
    compute_metrics,
    plot_confusion_matrix,
    print_metrics_summary,
    save_metrics,
    timed_predict,
)

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "centralized"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 7 – Centralized Baseline IDS")
    p.add_argument("--no-lr",        action="store_true", help="Skip Logistic Regression")
    p.add_argument("--sample-frac",  type=float, default=0.20,
                   help="Fraction of training data to use for RF (default 0.20 for speed)")
    p.add_argument("--n-estimators", type=int,   default=100,
                   help="Random Forest n_estimators (default 100)")
    p.add_argument("--random-state", type=int,   default=42)
    return p.parse_args()


def load_data(sample_frac: float, random_state: int):
    print("Loading preprocessed data ...")
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")
    lm      = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    class_names = list(lm.keys())

    print(f"  Full train  : {len(X_train):,}")
    print(f"  Test        : {len(X_test):,}")

    # Sub-sample training set for speed (RF on 1.8M rows takes ~1h+)
    if sample_frac < 1.0:
        rng = np.random.default_rng(random_state)
        n = int(len(X_train) * sample_frac)
        idx = rng.choice(len(X_train), size=n, replace=False)
        X_train = X_train[idx]
        y_train = y_train[idx]
        print(f"  Subsampled train: {len(X_train):,} ({sample_frac*100:.0f}%)")

    return X_train, y_train, X_test, y_test, class_names


# ─────────────────────────────────────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────────────────────────────────────

def run_random_forest(X_train, y_train, X_test, y_test, class_names,
                      n_estimators: int, random_state: int) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    print(f"\n{'═'*62}")
    print("  Random Forest Classifier")
    print(f"{'═'*62}")
    print(f"  n_estimators = {n_estimators}")
    print(f"  Training on  {len(X_train):,} samples ...")

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        class_weight="balanced",
        random_state=random_state,
        verbose=1,
    )

    t_start = time.perf_counter()
    rf.fit(X_train, y_train)
    train_time = time.perf_counter() - t_start
    print(f"  Training complete in {train_time:.2f}s")

    # Inference timing
    y_pred, inf_time = timed_predict(rf, X_test)
    ms_per = (inf_time / len(X_test)) * 1000

    metrics = compute_metrics(y_test, y_pred, class_names, label="Random Forest (Centralized)")
    metrics["train_time_s"]                = round(train_time, 3)
    metrics["inference_time_s"]            = round(inf_time, 4)
    metrics["inference_time_ms_per_sample"]= round(ms_per, 6)
    metrics["n_train_samples"]             = int(len(X_train))
    metrics["n_estimators"]                = n_estimators
    metrics["model"]                       = "RandomForestClassifier"
    metrics["phase"]                       = "Phase 7 – Centralized Baseline"

    print_metrics_summary(metrics)

    # Save model
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, RESULTS_DIR / "random_forest_model.pkl")
    print(f"  Model saved → {RESULTS_DIR / 'random_forest_model.pkl'}")

    # Save confusion matrix plot
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm, class_names,
        title="Random Forest – Confusion Matrix (Centralized Baseline)",
        save_path=str(RESULTS_DIR / "random_forest_confusion_matrix.png"),
        normalize=True,
    )

    # Save metrics JSON
    save_metrics(metrics, str(RESULTS_DIR / "random_forest_metrics.json"))
    print(f"  Metrics saved → {RESULTS_DIR / 'random_forest_metrics.json'}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────

def run_logistic_regression(X_train, y_train, X_test, y_test, class_names,
                             random_state: int) -> dict:
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'═'*62}")
    print("  Logistic Regression (Linear Baseline)")
    print(f"{'═'*62}")
    print(f"  Training on {len(X_train):,} samples ...")

    lr = LogisticRegression(
        max_iter=1000,
        solver="saga",
        multi_class="multinomial",
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
        C=1.0,
    )

    t_start = time.perf_counter()
    lr.fit(X_train, y_train)
    train_time = time.perf_counter() - t_start
    print(f"  Training complete in {train_time:.2f}s")

    y_pred, inf_time = timed_predict(lr, X_test)
    ms_per = (inf_time / len(X_test)) * 1000

    metrics = compute_metrics(y_test, y_pred, class_names,
                              label="Logistic Regression (Centralized)")
    metrics["train_time_s"]                = round(train_time, 3)
    metrics["inference_time_s"]            = round(inf_time, 4)
    metrics["inference_time_ms_per_sample"]= round(ms_per, 6)
    metrics["n_train_samples"]             = int(len(X_train))
    metrics["model"]                       = "LogisticRegression"
    metrics["phase"]                       = "Phase 7 – Centralized Baseline"

    print_metrics_summary(metrics)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm, class_names,
        title="Logistic Regression – Confusion Matrix (Centralized Baseline)",
        save_path=str(RESULTS_DIR / "logistic_regression_confusion_matrix.png"),
        normalize=True,
    )
    save_metrics(metrics, str(RESULTS_DIR / "logistic_regression_metrics.json"))
    print(f"  Metrics saved → {RESULTS_DIR / 'logistic_regression_metrics.json'}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Summary comparison
# ─────────────────────────────────────────────────────────────────────────────

def save_comparison(models_metrics: list) -> None:
    """Save side-by-side comparison table."""
    comparison = {}
    for m in models_metrics:
        comparison[m["model"]] = {
            "accuracy":           m["accuracy"],
            "precision_macro":    m["precision_macro"],
            "recall_macro":       m["recall_macro"],
            "f1_macro":           m["f1_macro"],
            "f1_weighted":        m["f1_weighted"],
            "fpr_macro":          m["fpr_macro"],
            "fnr_macro":          m["fnr_macro"],
            "train_time_s":       m.get("train_time_s"),
            "inference_time_s":   m.get("inference_time_s"),
        }

    out = RESULTS_DIR / "centralized_comparison.json"
    with open(out, "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\n{'═'*62}")
    print("  CENTRALIZED BASELINE COMPARISON")
    print(f"{'═'*62}")
    header = f"  {'Model':<30s} {'Acc':>6} {'F1-M':>6} {'FPR':>6} {'FNR':>6} {'Train(s)':>9}"
    print(header)
    print(f"  {'─'*60}")
    for name, vals in comparison.items():
        short_name = name.replace("Classifier", "").replace("Regression", "Reg").strip()
        print(f"  {short_name:<30s} "
              f"{vals['accuracy']:>6.4f} "
              f"{vals['f1_macro']:>6.4f} "
              f"{vals['fpr_macro']:>6.4f} "
              f"{vals['fnr_macro']:>6.4f} "
              f"{vals['train_time_s']:>9.2f}")
    print(f"\n  Comparison saved → {out}")


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test, class_names = load_data(
        args.sample_frac, args.random_state
    )

    all_metrics = []

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf_metrics = run_random_forest(
        X_train, y_train, X_test, y_test, class_names,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    all_metrics.append(rf_metrics)

    # ── Logistic Regression ───────────────────────────────────────────────────
    if not args.no_lr:
        lr_metrics = run_logistic_regression(
            X_train, y_train, X_test, y_test, class_names,
            random_state=args.random_state,
        )
        all_metrics.append(lr_metrics)

    # ── Comparison ────────────────────────────────────────────────────────────
    save_comparison(all_metrics)

    print(f"\n{'═'*62}")
    print("  Phase 7 COMPLETE ✅")
    print(f"  Results in: {RESULTS_DIR}")
    print(f"{'═'*62}")


if __name__ == "__main__":
    main()
