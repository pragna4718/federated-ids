"""
evaluation/metrics.py
=====================
Shared evaluation utilities for centralized and federated experiments.

Computes a full suite of IDS-relevant metrics and produces publication-quality plots.

Author: Federated-IDS Project – Phase 7/9
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ─────────────────────────────────────────────────────────────────────────────
# Core metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    label: str = "evaluation",
) -> Dict:
    """
    Compute a comprehensive set of IDS metrics.

    Parameters
    ----------
    y_true : np.ndarray  – Ground-truth integer labels
    y_pred : np.ndarray  – Predicted integer labels
    class_names : list   – Optional list of class name strings
    label : str          – Descriptive name for this evaluation

    Returns
    -------
    dict with keys:
        accuracy, precision_macro, recall_macro, f1_macro,
        precision_weighted, recall_weighted, f1_weighted,
        fpr_macro, fnr_macro, per_class, confusion_matrix,
        classification_report
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro  = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro   = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_w  = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w   = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Confusion matrix → per-class FPR and FNR
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    per_class: Dict[int, Dict] = {}
    fpr_list, fnr_list = [], []

    for i in range(n_classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)       # row i, all non-diagonal
        fp = int(cm[:, i].sum() - tp)       # col i, all non-diagonal
        tn = int(cm.sum() - tp - fn - fp)

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        support = int(cm[i, :].sum())

        cname = class_names[i] if class_names and i < len(class_names) else str(i)
        per_class[i] = {
            "class_name": cname,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(tp / (tp + fp) if (tp + fp) > 0 else 0.0, 4),
            "recall":    round(tp / (tp + fn) if (tp + fn) > 0 else 0.0, 4),
            "fpr":       round(fpr, 4),
            "fnr":       round(fnr, 4),
            "support":   support,
        }
        if support > 0:
            fpr_list.append(fpr)
            fnr_list.append(fnr)

    fpr_macro = float(np.mean(fpr_list)) if fpr_list else 0.0
    fnr_macro = float(np.mean(fnr_list)) if fnr_list else 0.0

    cls_report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )

    return {
        "label": label,
        "n_samples": int(len(y_true)),
        "accuracy":           round(acc, 4),
        "precision_macro":    round(prec_macro, 4),
        "recall_macro":       round(rec_macro, 4),
        "f1_macro":           round(f1_macro, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted":    round(rec_w, 4),
        "f1_weighted":        round(f1_w, 4),
        "fpr_macro":          round(fpr_macro, 4),
        "fnr_macro":          round(fnr_macro, 4),
        "per_class":          per_class,
        "confusion_matrix":   cm.tolist(),
        "classification_report": cls_report,
    }


def timed_predict(model, X: np.ndarray) -> Tuple[np.ndarray, float]:
    """Run model.predict(X) and return (predictions, elapsed_seconds)."""
    t0 = time.perf_counter()
    preds = model.predict(X)
    elapsed = time.perf_counter() - t0
    return preds, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics_summary(metrics: Dict) -> None:
    """Pretty-print a metrics dict to stdout."""
    lbl = metrics.get("label", "")
    print(f"\n{'─'*60}")
    print(f"  Results: {lbl}")
    print(f"{'─'*60}")
    print(f"  Accuracy          : {metrics['accuracy']:.4f}")
    print(f"  Precision (macro) : {metrics['precision_macro']:.4f}")
    print(f"  Recall    (macro) : {metrics['recall_macro']:.4f}")
    print(f"  F1-score  (macro) : {metrics['f1_macro']:.4f}")
    print(f"  F1-score  (wt'd)  : {metrics['f1_weighted']:.4f}")
    print(f"  FPR (macro)       : {metrics['fpr_macro']:.4f}")
    print(f"  FNR (macro)       : {metrics['fnr_macro']:.4f}")
    if "train_time_s" in metrics:
        print(f"  Training time     : {metrics['train_time_s']:.2f}s")
    if "inference_time_s" in metrics:
        print(f"  Inference time    : {metrics['inference_time_s']:.4f}s "
              f"({metrics.get('inference_time_ms_per_sample', 0):.4f} ms/sample)")
    print(f"{'─'*60}")
    print(metrics["classification_report"])


def save_metrics(metrics: Dict, path: str) -> None:
    """Save metrics dict as JSON (removes non-serialisable keys)."""
    safe = {k: v for k, v in metrics.items() if k != "classification_report"}
    safe["classification_report_text"] = metrics.get("classification_report", "")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(safe, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    normalize: bool = True,
    figsize: Tuple[int, int] = (14, 12),
) -> None:
    """
    Plot a (optionally normalised) confusion matrix using matplotlib only.

    Parameters
    ----------
    cm : np.ndarray         – Raw confusion matrix (counts)
    class_names : list      – Class name labels
    title : str
    save_path : str         – If given, saves the figure to this path
    normalize : bool        – If True, normalise rows to [0,1]
    figsize : tuple
    """
    try:
        import matplotlib
        matplotlib.use("Agg")          # non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
    except ImportError:
        print("  matplotlib not available – skipping confusion matrix plot")
        return

    if normalize:
        cm_plot = cm.astype(float)
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_plot = cm_plot / row_sums
        fmt_str = ".2f"
        vmax = 1.0
    else:
        cm_plot = cm.astype(int)
        fmt_str = "d"
        vmax = cm.max()

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n = len(class_names)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)

    thresh = vmax / 2.0
    for i in range(n):
        for j in range(n):
            val = cm_plot[i, j]
            txt = f"{val:{fmt_str}}" if val > 0 else ""
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=6)

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix saved → {save_path}")
    plt.close(fig)


def plot_fl_rounds(
    round_metrics: List[Dict],
    save_path: Optional[str] = None,
    title: str = "Federated Learning – Per-Round Metrics",
) -> None:
    """
    Plot FL accuracy, F1, and loss curves across rounds.

    Parameters
    ----------
    round_metrics : list of dicts, each with keys:
        round, accuracy, f1_macro, loss (optional)
    save_path : str
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    rounds = [m["round"] for m in round_metrics]
    accs   = [m.get("accuracy", 0)  for m in round_metrics]
    f1s    = [m.get("f1_macro", 0)  for m in round_metrics]
    losses = [m.get("loss", None)   for m in round_metrics]

    n_plots = 3 if any(l is not None for l in losses) else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))

    axes[0].plot(rounds, accs, "o-", color="#2196F3", linewidth=2, markersize=5)
    axes[0].set_title("Accuracy per Round", fontweight="bold")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rounds, f1s, "s-", color="#4CAF50", linewidth=2, markersize=5)
    axes[1].set_title("F1-score (Macro) per Round", fontweight="bold")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)

    if n_plots == 3:
        axes[2].plot(rounds, losses, "^-", color="#F44336", linewidth=2, markersize=5)
        axes[2].set_title("Loss per Round", fontweight="bold")
        axes[2].set_xlabel("Round")
        axes[2].set_ylabel("Loss")
        axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  FL round plot saved → {save_path}")
    plt.close(fig)
