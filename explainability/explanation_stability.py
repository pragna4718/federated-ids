"""
explainability/explanation_stability.py
=========================================
Gap 6 — Explanation Stability Measurement

Measures how much explanations change when privacy mechanisms (DP noise)
are applied to the model. This is the core Privacy–Explainability tradeoff
experiment.

Research question:
  "Does increasing DP noise reduce the interpretability or stability
   of IDS explanations?"

Stability metrics:
  1. Top-K feature agreement (Jaccard similarity of top-K feature sets)
     = |TopK(A) ∩ TopK(B)| / |TopK(A) ∪ TopK(B)|

  2. Rank correlation (Spearman's ρ between importance rankings)

  3. Importance vector cosine similarity

  4. Mean rank displacement (how much do ranks shift?)

Author: Federated-IDS Project – Gap 6
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Agreement metrics
# ─────────────────────────────────────────────────────────────────────────────

def topk_jaccard(
    imp_a: Dict,
    imp_b: Dict,
    k: int = 10,
) -> float:
    """
    Jaccard similarity of the top-k feature sets from two importance dicts.

    J = |A ∩ B| / |A ∪ B|  where A,B are sets of top-k feature names.
    J = 1.0 → identical top features; J = 0.0 → completely different.
    """
    top_a = {r["feature"] for r in imp_a["ranked"][:k]}
    top_b = {r["feature"] for r in imp_b["ranked"][:k]}
    intersection = len(top_a & top_b)
    union        = len(top_a | top_b)
    return round(float(intersection / union) if union > 0 else 1.0, 4)


def spearman_rank_correlation(
    imp_a: Dict,
    imp_b: Dict,
    feature_names: List[str],
) -> float:
    """
    Spearman's rank correlation between importance vectors.

    Higher ρ → more stable explanations across privacy levels.
    """
    from scipy.stats import spearmanr

    # Build aligned importance vectors
    all_a = imp_a.get("all_importances", {})
    all_b = imp_b.get("all_importances", {})

    vals_a, vals_b = [], []
    for feat in feature_names:
        a_val = all_a.get(feat, 0)
        b_val = all_b.get(feat, 0)
        if isinstance(a_val, dict):
            a_val = a_val.get("mean", 0)
        if isinstance(b_val, dict):
            b_val = b_val.get("mean", 0)
        vals_a.append(float(a_val))
        vals_b.append(float(b_val))

    if len(vals_a) < 2:
        return 0.0
    rho, _ = spearmanr(vals_a, vals_b)
    return round(float(rho) if not np.isnan(rho) else 0.0, 4)


def cosine_similarity(
    imp_a: Dict,
    imp_b: Dict,
    feature_names: List[str],
) -> float:
    """Cosine similarity between importance vectors."""
    all_a = imp_a.get("all_importances", {})
    all_b = imp_b.get("all_importances", {})

    def get_val(d, f):
        v = d.get(f, 0)
        return float(v.get("mean", 0) if isinstance(v, dict) else v)

    va = np.array([get_val(all_a, f) for f in feature_names])
    vb = np.array([get_val(all_b, f) for f in feature_names])

    norm_a, norm_b = np.linalg.norm(va), np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round(float(np.dot(va, vb) / (norm_a * norm_b)), 4)


def mean_rank_displacement(
    imp_a: Dict,
    imp_b: Dict,
    feature_names: List[str],
    top_k: int = 20,
) -> float:
    """
    Mean rank displacement for the top-k features of model A.

    Measures: on average, by how many positions does each top-k feature
    from model A shift when model B is used instead?
    """
    rank_a = {r["feature"]: r["rank"] for r in imp_a["ranked"]}
    rank_b = {r["feature"]: r["rank"] for r in imp_b["ranked"]}

    top_feats = [r["feature"] for r in imp_a["ranked"][:top_k]]
    displacements = []
    for feat in top_feats:
        r_a = rank_a.get(feat, top_k + 1)
        r_b = rank_b.get(feat, top_k + 1)
        displacements.append(abs(r_b - r_a))

    return round(float(np.mean(displacements)) if displacements else 0.0, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Stability comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare_explanations(
    baseline_imp: Dict,
    compare_imp: Dict,
    feature_names: List[str],
    label_baseline: str = "No DP",
    label_compare: str = "With DP",
    top_k: int = 10,
) -> Dict:
    """
    Compute all explanation stability metrics between two importance dicts.

    Returns dict with: jaccard, spearman_rho, cosine_sim, mean_rank_disp,
    interpretation.
    """
    jaccard  = topk_jaccard(baseline_imp, compare_imp, k=top_k)
    spearman = spearman_rank_correlation(baseline_imp, compare_imp, feature_names)
    cosine   = cosine_similarity(baseline_imp, compare_imp, feature_names)
    rank_disp= mean_rank_displacement(baseline_imp, compare_imp, feature_names, top_k=top_k)

    # Qualitative stability level
    if jaccard >= 0.8 and spearman >= 0.8:
        stability = "HIGH (explanations highly consistent)"
    elif jaccard >= 0.5 or spearman >= 0.5:
        stability = "MEDIUM (partial consistency)"
    else:
        stability = "LOW (explanations significantly changed)"

    return {
        "baseline":           label_baseline,
        "comparison":         label_compare,
        "top_k":              top_k,
        "jaccard_topk":       jaccard,
        "spearman_rho":       spearman,
        "cosine_similarity":  cosine,
        "mean_rank_displacement": rank_disp,
        "stability_level":    stability,
        "interpretation": (
            f"Top-{top_k} feature agreement (Jaccard): {jaccard:.2f}, "
            f"Rank correlation (Spearman ρ): {spearman:.2f}. "
            f"Stability: {stability}."
        ),
    }


def sweep_dp_stability(
    importance_by_sigma: Dict[float, Dict],
    feature_names: List[str],
    baseline_sigma: float = 0.0,
    top_k: int = 10,
) -> List[Dict]:
    """
    Compare stability at each DP noise level against the baseline.

    Parameters
    ----------
    importance_by_sigma : dict mapping sigma → importance dict
    baseline_sigma      : the reference sigma (usually 0 = no DP)

    Returns list of comparison dicts for plotting.
    """
    baseline = importance_by_sigma.get(baseline_sigma)
    if baseline is None:
        baseline = list(importance_by_sigma.values())[0]

    results = []
    for sigma, imp in sorted(importance_by_sigma.items()):
        comp = compare_explanations(
            baseline, imp, feature_names,
            label_baseline=f"σ={baseline_sigma}",
            label_compare=f"σ={sigma}",
            top_k=top_k,
        )
        comp["sigma"] = sigma
        results.append(comp)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_stability_vs_privacy(
    stability_results: List[Dict],
    save_path: Optional[str] = None,
    title: str = "Explanation Stability vs DP Noise Level",
) -> None:
    """
    Plot explanation stability metrics vs DP noise level σ.

    Shows: Jaccard (top-k agreement), Spearman ρ, Cosine similarity.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    sigmas   = [r["sigma"]            for r in stability_results]
    jaccard  = [r["jaccard_topk"]     for r in stability_results]
    spearman = [r["spearman_rho"]     for r in stability_results]
    cosine   = [r["cosine_similarity"]for r in stability_results]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sigmas, jaccard,  "o-", color="#2196F3", label=f"Jaccard (top-{stability_results[0]['top_k']})",
            linewidth=2, markersize=7)
    ax.plot(sigmas, spearman, "s-", color="#4CAF50", label="Spearman ρ",
            linewidth=2, markersize=7)
    ax.plot(sigmas, cosine,   "^-", color="#FF9800", label="Cosine Similarity",
            linewidth=2, markersize=7)

    ax.axhline(0.8, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Stability threshold (0.8)")
    ax.set_xlabel("DP Noise Level σ", fontsize=11)
    ax.set_ylabel("Stability Score", fontsize=11)
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_ylim(-0.1, 1.1)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Stability vs privacy plot → {save_path}")
    plt.close(fig)
