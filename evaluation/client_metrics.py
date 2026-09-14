"""
evaluation/client_metrics.py
==============================
Gap 3 — Per-client and fairness evaluation utilities.

Every FL round and final model evaluation calls these functions
to ensure that global accuracy cannot hide poor performance on
individual clients or minority organisations.

Metrics per client:
  accuracy, precision, recall, f1, fpr, fnr

Fairness metrics:
  mean_f1, min_f1, max_f1, std_f1, performance_gap, jain_index

The critical research question answered here:
  "Does the global model serve all organisations equally?"

Author: Federated-IDS Project – Gap 3
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix,
)


# ─────────────────────────────────────────────────────────────────────────────
# Per-client evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_client(
    model,
    X_client: np.ndarray,
    y_client: np.ndarray,
    class_names: Optional[List[str]] = None,
    client_id: int = 0,
    client_name: str = "",
) -> Dict:
    """
    Evaluate a global model on one client's local data.

    Parameters
    ----------
    model      : trained sklearn model with predict()
    X_client   : client's local features (never sent to server in real FL)
    y_client   : client's local labels
    class_names: ordered class name strings
    client_id  : integer client index
    client_name: human-readable client name

    Returns
    -------
    dict with: client_id, accuracy, f1_macro, f1_weighted,
               precision_macro, recall_macro, fpr_macro, fnr_macro,
               n_samples, n_classes_local, per_class
    """
    # Guard: skip empty clients (possible in extreme quantity-heterogeneity)
    if len(X_client) == 0:
        return {
            "client_id": client_id, "client_name": client_name or f"client_{client_id}",
            "n_samples": 0, "n_classes_local": 0, "local_classes": [],
            "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
            "precision_macro": 0.0, "recall_macro": 0.0,
            "fpr_macro": 0.0, "fnr_macro": 0.0, "skipped": True,
        }
    y_pred = model.predict(X_client)

    acc   = float(accuracy_score(y_client, y_pred))
    f1_m  = float(f1_score(y_client, y_pred, average="macro",    zero_division=0))
    f1_w  = float(f1_score(y_client, y_pred, average="weighted", zero_division=0))
    prec  = float(precision_score(y_client, y_pred, average="macro", zero_division=0))
    rec   = float(recall_score(y_client, y_pred,    average="macro", zero_division=0))

    # FPR / FNR via confusion matrix
    cm = confusion_matrix(y_client, y_pred)
    fprs, fnrs = [], []
    for i in range(cm.shape[0]):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        fnrs.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)

    local_classes = sorted(np.unique(y_client).tolist())

    return {
        "client_id":       client_id,
        "client_name":     client_name or f"client_{client_id}",
        "n_samples":       int(len(y_client)),
        "n_classes_local": int(len(local_classes)),
        "local_classes":   local_classes,
        "accuracy":        round(acc,  4),
        "f1_macro":        round(f1_m, 4),
        "f1_weighted":     round(f1_w, 4),
        "precision_macro": round(prec, 4),
        "recall_macro":    round(rec,  4),
        "fpr_macro":       round(float(np.mean(fprs)), 4),
        "fnr_macro":       round(float(np.mean(fnrs)), 4),
    }


def evaluate_all_clients(
    model,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    class_names: Optional[List[str]] = None,
    client_names: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Evaluate a global model on every client's local data.

    Returns list of per-client metric dicts.
    """
    results = []
    for cid, (X_c, y_c) in enumerate(client_data):
        name = (client_names[cid] if client_names and cid < len(client_names)
                else f"client_{cid}")
        if len(X_c) == 0:
            results.append({
                "client_id": cid, "client_name": name,
                "n_samples": 0, "n_classes_local": 0, "local_classes": [],
                "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
                "precision_macro": 0.0, "recall_macro": 0.0,
                "fpr_macro": 0.0, "fnr_macro": 0.0, "skipped": True,
            })
            continue
        m = evaluate_client(model, X_c, y_c, class_names, cid, name)
        results.append(m)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Fairness metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_fairness_metrics(client_results: List[Dict]) -> Dict:
    """
    Compute fairness metrics over all clients.

    Jain's Fairness Index:
        J = (Σ x_i)² / (n × Σ x_i²)
    where x_i = client_i F1-macro. J=1 means perfect fairness.

    Performance gap = max_F1 - min_F1

    Returns dict with mean, min, max, std, gap, jain_index (all for F1-macro)
    plus worst_client_id and best_client_id.
    """
    if not client_results:
        return {}

    f1s = np.array([r["f1_macro"] for r in client_results])
    accs = np.array([r["accuracy"] for r in client_results])

    n = len(f1s)
    jain = float((f1s.sum() ** 2) / (n * (f1s ** 2).sum())) if (f1s ** 2).sum() > 0 else 0.0

    worst_idx = int(np.argmin(f1s))
    best_idx  = int(np.argmax(f1s))

    return {
        "n_clients":          n,
        "mean_f1":            round(float(f1s.mean()),  4),
        "min_f1":             round(float(f1s.min()),   4),
        "max_f1":             round(float(f1s.max()),   4),
        "std_f1":             round(float(f1s.std()),   4),
        "performance_gap":    round(float(f1s.max() - f1s.min()), 4),
        "jain_fairness_index":round(jain, 4),
        "worst_client_id":    worst_idx,
        "worst_client_name":  client_results[worst_idx]["client_name"],
        "worst_client_f1":    round(float(f1s[worst_idx]), 4),
        "best_client_id":     best_idx,
        "best_client_name":   client_results[best_idx]["client_name"],
        "best_client_f1":     round(float(f1s[best_idx]),  4),
        "mean_accuracy":      round(float(accs.mean()), 4),
        "min_accuracy":       round(float(accs.min()),  4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Print helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_client_metrics(client_results: List[Dict], fairness: Dict) -> None:
    """Pretty-print per-client and fairness metrics."""
    print(f"\n  {'Client':<28} {'Acc':>6} {'F1-M':>6} {'F1-W':>6} {'FPR':>6} {'FNR':>6} {'N':>8}")
    print(f"  {'─'*70}")
    for r in client_results:
        marker = " ⚠️" if r["client_id"] == fairness.get("worst_client_id") else ""
        print(f"  {r['client_name']:<28} {r['accuracy']:>6.4f} {r['f1_macro']:>6.4f} "
              f"{r['f1_weighted']:>6.4f} {r['fpr_macro']:>6.4f} {r['fnr_macro']:>6.4f} "
              f"{r['n_samples']:>8,}{marker}")
    print(f"  {'─'*70}")
    print(f"  {'Mean / Fairness':<28} {fairness.get('mean_accuracy',0):>6.4f} "
          f"{fairness.get('mean_f1',0):>6.4f}")
    print(f"  Jain's Index: {fairness.get('jain_fairness_index',0):.4f}  "
          f"Perf Gap: {fairness.get('performance_gap',0):.4f}  "
          f"Worst: {fairness.get('worst_client_name','')} "
          f"(F1={fairness.get('worst_client_f1',0):.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_client_f1_bar(
    client_results: List[Dict],
    title: str = "Per-Client F1-macro",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart of per-client F1-macro scores."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    names = [r["client_name"].replace("_", "\n") for r in client_results]
    f1s   = [r["f1_macro"] for r in client_results]
    accs  = [r["accuracy"] for r in client_results]
    colors = ["#E91E63" if f == min(f1s) else "#4CAF50" if f == max(f1s) else "#2196F3"
              for f in f1s]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # F1 bar
    bars = axes[0].bar(range(len(names)), f1s, color=colors, alpha=0.85, edgecolor="white")
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_title("F1-macro per Client", fontweight="bold")
    axes[0].set_ylabel("F1-macro")
    axes[0].axhline(float(np.mean(f1s)), color="gray", linestyle="--",
                    linewidth=1.5, label=f"Mean={np.mean(f1s):.3f}")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, f1s):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

    # Accuracy bar
    axes[1].bar(range(len(names)), accs, color="#FF9800", alpha=0.8, edgecolor="white")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_title("Accuracy per Client", fontweight="bold")
    axes[1].set_ylabel("Accuracy")
    axes[1].axhline(float(np.mean(accs)), color="gray", linestyle="--",
                    linewidth=1.5, label=f"Mean={np.mean(accs):.3f}")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Client F1 bar → {save_path}")
    plt.close(fig)


def plot_client_f1_rounds(
    round_client_metrics: List[List[Dict]],
    client_names: List[str],
    title: str = "Per-Client F1 over Rounds",
    save_path: Optional[str] = None,
) -> None:
    """
    Line plot of each client's F1-macro over FL rounds.

    Parameters
    ----------
    round_client_metrics : list[round] of list[client] of metric dicts
    client_names         : ordered client name strings
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    palette = ["#E91E63", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0",
               "#00BCD4", "#FF5722", "#607D8B"]
    rounds  = list(range(1, len(round_client_metrics) + 1))
    n_clients = len(client_names)

    fig, ax = plt.subplots(figsize=(11, 5))
    for cid in range(n_clients):
        f1s = [round_client_metrics[rnd][cid]["f1_macro"]
               if cid < len(round_client_metrics[rnd]) else 0
               for rnd in range(len(rounds))]
        ax.plot(rounds, f1s, "o-", color=palette[cid % len(palette)],
                label=client_names[cid], linewidth=2, markersize=5)

    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("F1-macro")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Client F1 rounds → {save_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Save helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_client_metrics(
    client_results: List[Dict],
    fairness: Dict,
    path: str,
) -> None:
    """Save per-client metrics + fairness summary as JSON."""
    out = {"per_client": client_results, "fairness": fairness}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
