"""
zero_day/evaluation.py
========================
Gap 4 — Zero-Day Attack Evaluation Metrics

Evaluates how well a model trained on known attacks detects
a completely unseen (zero-day) attack class.

The evaluation distinguishes:
  known_performance  — classification on classes seen during training
  zeroday_detection  — recall/FPR on unseen attack class

Zero-day detection strategy:
  A model trained on K known classes will output probabilities for K classes.
  When given a zero-day sample, it will misclassify it as one of the K classes.
  We measure:
    - zeroday_recall: fraction of ZD samples NOT classified as BENIGN
      (any attack prediction counts as "detected")
    - binary_recall: fraction predicted as non-BENIGN (any attack class)
    - false_negative_rate: fraction missed (predicted BENIGN)

This is a BINARY evaluation for zero-day:
  ZD detected  = predicted as ANY attack class (non-zero label)
  ZD missed    = predicted as BENIGN (label 0)

Author: Federated-IDS Project – Gap 4
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


# ─────────────────────────────────────────────────────────────────────────────
# Known attack evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_known(
    model,
    X_test_known: np.ndarray,
    y_test_known: np.ndarray,
    known_class_names: List[str],
    label: str = "Known Attacks",
) -> Dict:
    """Evaluate model on the known attack test set (standard multi-class)."""
    y_pred = model.predict(X_test_known)

    acc = float(accuracy_score(y_test_known, y_pred))
    f1m = float(f1_score(y_test_known, y_pred, average="macro",    zero_division=0))
    f1w = float(f1_score(y_test_known, y_pred, average="weighted", zero_division=0))

    return {
        "label":          label,
        "n_samples":      int(len(y_test_known)),
        "accuracy":       round(acc, 4),
        "f1_macro":       round(f1m, 4),
        "f1_weighted":    round(f1w, 4),
        "evaluation_type": "known_attacks",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Zero-day detection evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_zeroday(
    model,
    X_test_zd: np.ndarray,
    benign_label: int = 0,
    unseen_class_name: str = "Unknown",
    label: str = "Zero-Day",
) -> Dict:
    """
    Evaluate zero-day detection on held-out attack class.

    The model has never seen this class during training.
    We check: does it at least classify these samples as ATTACK
    rather than BENIGN?

    Detection = predicting ANY non-BENIGN class.
    Miss      = predicting BENIGN.

    Parameters
    ----------
    model           : trained model (knows K classes)
    X_test_zd       : feature matrix of zero-day attack samples
    benign_label    : label index for BENIGN class (usually 0)
    unseen_class_name: human-readable name of the attack

    Returns
    -------
    dict with: n_samples, detected, missed, zeroday_recall,
               zeroday_miss_rate, predicted_as_distribution
    """
    if len(X_test_zd) == 0:
        return {"label": label, "n_samples": 0, "zeroday_recall": 0.0,
                "note": "No zero-day test samples"}

    y_pred = model.predict(X_test_zd)

    detected = int((y_pred != benign_label).sum())
    missed   = int((y_pred == benign_label).sum())
    n        = int(len(X_test_zd))

    zd_recall   = float(detected / n) if n > 0 else 0.0
    miss_rate   = float(missed  / n) if n > 0 else 0.0

    # Distribution of what the model predicted
    unique, counts = np.unique(y_pred, return_counts=True)
    pred_dist = {int(k): int(v) for k, v in zip(unique, counts)}

    return {
        "label":               label,
        "unseen_class_name":   unseen_class_name,
        "n_samples":           n,
        "detected":            detected,
        "missed_as_benign":    missed,
        "zeroday_recall":      round(zd_recall, 4),   # fraction detected as any attack
        "zeroday_miss_rate":   round(miss_rate, 4),   # fraction missed (predicted benign)
        "predicted_as_distribution": pred_dist,
        "interpretation": (
            f"{detected}/{n} ({zd_recall*100:.1f}%) of '{unseen_class_name}' samples "
            f"were detected as SOME attack class. "
            f"{missed}/{n} ({miss_rate*100:.1f}%) were missed (predicted BENIGN)."
        ),
        "evaluation_type": "zero_day",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Combined report
# ─────────────────────────────────────────────────────────────────────────────

def zero_day_report(
    known_metrics: Dict,
    zd_metrics: Dict,
    experiment_name: str,
    save_path: Optional[str] = None,
) -> Dict:
    """Combine known + zero-day metrics into a single report dict."""
    report = {
        "experiment":    experiment_name,
        "known_attacks": known_metrics,
        "zero_day":      zd_metrics,
        "summary": {
            "known_f1_macro":    known_metrics.get("f1_macro"),
            "known_accuracy":    known_metrics.get("accuracy"),
            "zd_recall":         zd_metrics.get("zeroday_recall"),
            "zd_miss_rate":      zd_metrics.get("zeroday_miss_rate"),
            "unseen_class":      zd_metrics.get("unseen_class_name"),
        },
    }
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Zero-day report → {save_path}")
    return report


def print_zeroday_summary(known: Dict, zd: Dict) -> None:
    """Pretty-print zero-day evaluation results."""
    print(f"\n  {'─'*60}")
    print(f"  Known Attack Performance:")
    print(f"    Accuracy : {known.get('accuracy', 0):.4f}")
    print(f"    F1-macro : {known.get('f1_macro', 0):.4f}")
    print(f"\n  Zero-Day Detection ({zd.get('unseen_class_name', '?')}):")
    print(f"    Samples  : {zd.get('n_samples', 0):,}")
    print(f"    Detected : {zd.get('detected', 0):,}  ({zd.get('zeroday_recall', 0)*100:.1f}%)")
    print(f"    Missed   : {zd.get('missed_as_benign', 0):,}  ({zd.get('zeroday_miss_rate', 0)*100:.1f}%)")
    print(f"  {'─'*60}")
