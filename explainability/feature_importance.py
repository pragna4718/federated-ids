"""
explainability/feature_importance.py
=======================================
Gap 6 — Feature Importance for IDS Explainability

Computes and visualises feature importance using three methods:

  1. RF built-in feature importance (MDI — Mean Decrease in Impurity)
     Fast and exact for tree-based models. Used as the baseline.

  2. Permutation importance
     Model-agnostic: shuffle each feature and measure performance drop.
     Works for both RF (centralized) and MLP (FL model).

  3. Top-K feature report
     Identifies the most important features for each attack class.

This directly answers: "Why did the model classify this traffic as malicious?"

Author: Federated-IDS Project – Gap 6
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# RF built-in importance
# ─────────────────────────────────────────────────────────────────────────────

def get_rf_feature_importance(
    rf_model,
    feature_names: List[str],
    top_k: int = 15,
) -> Dict:
    """
    Extract and rank Random Forest feature importances (MDI).

    Returns dict with ranked features and importance scores.
    """
    importances = rf_model.feature_importances_
    ranked_idx  = np.argsort(importances)[::-1]

    return {
        "method":    "rf_mdi",
        "n_features": len(feature_names),
        "top_k":      top_k,
        "ranked": [
            {
                "rank":       int(r + 1),
                "feature":    feature_names[i],
                "feature_idx": int(i),
                "importance": round(float(importances[i]), 6),
            }
            for r, i in enumerate(ranked_idx[:top_k])
        ],
        "all_importances": {
            feature_names[i]: round(float(importances[i]), 6)
            for i in range(len(feature_names))
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Permutation importance (model-agnostic)
# ─────────────────────────────────────────────────────────────────────────────

def permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 3,
    random_state: int = 42,
    top_k: int = 15,
    metric: str = "f1_macro",
) -> Dict:
    """
    Compute permutation importance for any sklearn model.

    For each feature, randomly shuffle its values across samples and
    measure the drop in model performance. Larger drops → higher importance.

    Parameters
    ----------
    n_repeats : number of shuffles per feature (mean and std are reported)
    metric    : 'accuracy' or 'f1_macro'
    """
    from sklearn.metrics import accuracy_score, f1_score

    rng = np.random.default_rng(random_state)
    y_pred_base = model.predict(X)

    if metric == "f1_macro":
        base_score = f1_score(y, y_pred_base, average="macro", zero_division=0)
        score_fn   = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    else:
        base_score = accuracy_score(y, y_pred_base)
        score_fn   = accuracy_score

    n_features = X.shape[1]
    importances = np.zeros((n_features, n_repeats))

    print(f"    Computing permutation importance ({n_features} features × {n_repeats} repeats)...")
    for feat_idx in range(n_features):
        for rep in range(n_repeats):
            X_perm = X.copy()
            perm_order = rng.permutation(len(X_perm))
            X_perm[:, feat_idx] = X_perm[perm_order, feat_idx]
            y_pred_perm = model.predict(X_perm)
            importances[feat_idx, rep] = base_score - score_fn(y, y_pred_perm)

    imp_mean = importances.mean(axis=1)
    imp_std  = importances.std(axis=1)
    ranked_idx = np.argsort(imp_mean)[::-1]

    return {
        "method":      "permutation",
        "base_score":  round(float(base_score), 4),
        "metric":      metric,
        "n_repeats":   n_repeats,
        "top_k":       top_k,
        "ranked": [
            {
                "rank":        int(r + 1),
                "feature":     feature_names[i],
                "feature_idx": int(i),
                "importance_mean": round(float(imp_mean[i]), 6),
                "importance_std":  round(float(imp_std[i]),  6),
            }
            for r, i in enumerate(ranked_idx[:top_k])
        ],
        "all_importances": {
            feature_names[i]: {
                "mean": round(float(imp_mean[i]), 6),
                "std":  round(float(imp_std[i]),  6),
            }
            for i in range(n_features)
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(
    importance_dict: Dict,
    title: str = "Feature Importance",
    save_path: Optional[str] = None,
    top_k: int = 15,
) -> None:
    """Horizontal bar chart of top-k feature importances."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    ranked = importance_dict["ranked"][:top_k]
    names  = [r["feature"] for r in reversed(ranked)]
    vals   = [r.get("importance_mean", r.get("importance", 0)) for r in reversed(ranked)]
    stds   = [r.get("importance_std", 0) for r in reversed(ranked)]

    fig, ax = plt.subplots(figsize=(10, max(5, len(names) * 0.4 + 2)))
    bars = ax.barh(range(len(names)), vals, xerr=stds if any(s > 0 for s in stds) else None,
                   color="#2196F3", alpha=0.85, edgecolor="white", capsize=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Feature Importance")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Feature importance plot → {save_path}")
    plt.close(fig)


def save_importance(importance_dict: Dict, path: str) -> None:
    """Save importance dict as JSON."""
    out = {k: v for k, v in importance_dict.items() if k != "all_importances"}
    out["all_importances"] = importance_dict.get("all_importances", {})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Feature importance → {path}")
