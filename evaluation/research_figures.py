"""
evaluation/research_figures.py
==============================
IEEE Conference Research Figure Export System for Federated-IDS.

Generates publication-grade figures (300 DPI PNG, PDF, SVG) under
`results/figures/<category>/` strictly from actual experimental JSON/NPY
artifacts (and explicitly marks illustrative system diagrams).

Categories:
  - architecture/
  - federated_learning/
  - aggregation/
  - differential_privacy/
  - zero_day/
  - concept_drift/
  - explainability/
  - fairness/
  - computational_cost/
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.results_loader import (
    load_all_experimental_results,
    load_label_and_feature_metadata,
    load_noniid_client_distribution,
)
from evaluation.ieee_theme import (
    CLIENT_COLORS,
    FIGURES_DIR,
    METHOD_MARKERS,
    PALETTE,
    apply_ieee_style,
    ensure_figure_dirs,
    save_ieee_figure,
)


def _add_provenance_footer(fig: plt.Figure, text: str) -> None:
    fig.text(
        0.01,
        -0.02,
        text,
        fontsize=7.5,
        color=PALETTE["subtext"],
        style="italic",
        ha="left",
        va="top",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Architecture Diagram
# ─────────────────────────────────────────────────────────────────────────────

def generate_architecture_figure(base_dir: Optional[Path] = None) -> List[Path]:
    """
    A. Federated Learning Architecture Diagram showing Org 1-3, local training,
    raw data boundary, encrypted/clipped model updates, central aggregation server,
    and iterative global model distribution.
    """
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        5.0,
        6.9,
        "Federated-IDS System Architecture & Privacy Isolation Boundary",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
    )
    ax.text(
        5.0,
        6.55,
        "[Illustrative Architecture] Decentralized Multi-Organization Intrusion Detection",
        ha="center",
        va="center",
        fontsize=9,
        color=PALETTE["subtext"],
        style="italic",
    )

    # Central Server Box
    srv_box = FancyBboxPatch(
        (2.3, 5.15),
        5.4,
        1.05,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor="#EFF6FF",
        edgecolor=PALETTE["fedavg"],
        linewidth=1.6,
    )
    ax.add_patch(srv_box)
    ax.text(
        5.0,
        5.82,
        "Central Aggregation Server",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["fedavg"],
    )
    ax.text(
        5.0,
        5.45,
        "Aggregation: FedAvg / FedProx / Coord-Median / Trimmed Mean\n"
        "Maintains Global IDS Model W^(t+1) & Evaluates Held-Out Test Set",
        ha="center",
        va="center",
        fontsize=8.3,
        color=PALETTE["text"],
    )

    # Communication Layer / DP Banner
    comm_box = FancyBboxPatch(
        (0.6, 3.92),
        8.8,
        0.68,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor="#F5F3FF",
        edgecolor=PALETTE["fedprox"],
        linewidth=1.2,
        linestyle="--",
    )
    ax.add_patch(comm_box)
    ax.text(
        5.0,
        4.26,
        "Parameter-Only Communication Channel (Rounds t = 1 ... T)\n"
        "Update-Level L2 Clipping (C=1.0) + Gaussian Noise N(0, (sigma*C)^2) | Zero Raw Traffic Shared",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#5B21B6",
    )

    # Privacy Isolation Boundary line
    ax.plot([0.35, 9.65], [3.50, 3.50], color=PALETTE["danger"], linestyle=":", linewidth=1.6)
    ax.text(
        5.0,
        3.56,
        "STRICT DATA ISOLATION BOUNDARY (Raw Network Flows Stay On-Premises)",
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="none"),
    )

    # 3 Organizations (matching final_demo.py & Reviewer specs)
    orgs = [
        (
            0.45,
            "Org 1: ISP / Cloud Provider",
            "Local Dataset D_1 (DoS-Heavy)\nLocal MLP Training -> W_1^(t)",
            CLIENT_COLORS[0],
            "#EFF6FF",
        ),
        (
            3.60,
            "Org 2: Enterprise IT",
            "Local Dataset D_2 (BruteForce/Bot)\nLocal MLP Training -> W_2^(t)",
            CLIENT_COLORS[1],
            "#ECFDF5",
        ),
        (
            6.75,
            "Org 3: Web-Facing Org",
            "Local Dataset D_3 (Web / PortScan)\nLocal MLP Training -> W_3^(t)",
            CLIENT_COLORS[2],
            "#F5F3FF",
        ),
    ]

    for x0, title, desc, edge_c, fill_c in orgs:
        org_box = FancyBboxPatch(
            (x0, 1.50),
            2.8,
            1.70,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fill_c,
            edgecolor=edge_c,
            linewidth=1.4,
        )
        ax.add_patch(org_box)
        ax.text(
            x0 + 1.4,
            2.90,
            title,
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=edge_c,
        )
        ax.text(
            x0 + 1.4,
            2.38,
            desc,
            ha="center",
            va="center",
            fontsize=7.9,
            color=PALETTE["text"],
        )

        # Raw local data badge inside org
        raw_box = FancyBboxPatch(
            (x0 + 0.14, 1.66),
            2.52,
            0.36,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#FFFFFF",
            edgecolor=edge_c,
            linewidth=0.9,
        )
        ax.add_patch(raw_box)
        ax.text(
            x0 + 1.4,
            1.84,
            "Raw Flows (77 Features, On-Prem)",
            ha="center",
            va="center",
            fontsize=6.6,
            color=PALETTE["subtext"],
            fontweight="bold",
        )

        # Segmented arrows so no arrow crosses inside the communication banner text
        cx = x0 + 1.4
        for y_start, y_end in [(3.25, 3.88), (4.64, 5.10)]:
            up_arr = FancyArrowPatch(
                (cx - 0.25, y_start),
                (cx - 0.25, y_end),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.5,
                color=PALETTE["coordinate_median"],
            )
            ax.add_patch(up_arr)
            dn_arr = FancyArrowPatch(
                (cx + 0.25, y_end),
                (cx + 0.25, y_start),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.5,
                linestyle="--",
                color=PALETTE["fedavg"],
            )
            ax.add_patch(dn_arr)

    # Arrow legend strip at bottom
    leg_box = FancyBboxPatch(
        (0.20, 0.30),
        9.60,
        0.86,
        boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.0,
    )
    ax.add_patch(leg_box)
    ax.text(
        5.0,
        0.90,
        "Repeated Federated Rounds (t = 1 ... T) | 5-Client Benchmark adds Financial/Critical Infra & Balanced SOC",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["text"],
    )
    ax.text(
        5.0,
        0.54,
        "Solid Green Arrows: Local Parameter Updates (W_k) -> Server   |   "
        "Dashed Blue Arrows: Aggregated Global Model W^(t+1) -> Clients",
        ha="center",
        va="center",
        fontsize=7.7,
        color=PALETTE["subtext"],
    )

    return save_ieee_figure(fig, "architecture", "federated_architecture", base_dir=base_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Federated Learning Convergence, Client Perf & Non-IID Distribution
# ─────────────────────────────────────────────────────────────────────────────

def generate_federated_convergence_figure(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> List[Path]:
    """B. Federated Training Convergence (Accuracy & Macro F1 vs Rounds + Centralized Baseline)."""
    apply_ieee_style()
    iid_r = results.get("fl_iid_rounds") or []
    noniid_r = results.get("fl_noniid_rounds") or []
    fedprox_r = results.get("fl_fedprox_rounds") or []
    cent = results.get("centralized_rf")

    if not (iid_r or noniid_r or fedprox_r):
        return []

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    series = [
        ("FL IID (FedAvg)", iid_r, PALETTE["coordinate_median"], METHOD_MARKERS["coordinate_median"], "-"),
        ("FL Non-IID (FedAvg)", noniid_r, PALETTE["fedavg"], METHOD_MARKERS["fedavg"], "-"),
        ("FL Non-IID (FedProx, μ=0.01)", fedprox_r, PALETTE["fedprox"], METHOD_MARKERS["fedprox"], "--"),
    ]

    for ax, metric_key, ylabel, title in [
        (axes[0], "accuracy", "Test Accuracy (%)", "(a) Global Test Accuracy"),
        (axes[1], "f1_macro", "Macro F1-Score (%)", "(b) Global Macro F1-Score"),
    ]:
        for idx_s, (label, rows, color, marker, ls) in enumerate(series):
            if not rows:
                continue
            xs = [r["round"] for r in rows]
            ys = [r.get(metric_key, 0.0) * 100.0 for r in rows]
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)
            dy = 5 if idx_s == 2 else (-6 if idx_s == 1 else 0)
            ax.annotate(
                f"{ys[-1]:.1f}%",
                xy=(xs[-1], ys[-1]),
                xytext=(5, dy),
                textcoords="offset points",
                fontsize=7.6,
                color=color,
                fontweight="bold",
                va="center",
            )

        if cent and metric_key in cent:
            cval = cent[metric_key] * 100.0
            ax.axhline(
                cval,
                color=PALETTE["centralized"],
                linestyle=":",
                linewidth=1.8,
                label=f"Centralized RF ({cval:.1f}%)",
            )

        ax.set_title(title)
        ax.set_xlabel("Communication Round")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 105)
        if iid_r:
            ax.set_xlim(0.8, max(r["round"] for r in iid_r) + 0.9)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.suptitle(
        "Federated Learning Convergence on CICIDS-2017 (Actual Experimental Results)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    _add_provenance_footer(
        fig,
        "Source: results/comparison/ & results/federated/research_noniid/ (8,000 train / 1,500 test synthetic CICIDS-2017).",
    )
    fig.tight_layout()
    return save_ieee_figure(fig, "federated_learning", "federated_convergence", base_dir=base_dir)


def generate_client_performance_figure(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> List[Path]:
    """C. Grouped Bar Chart of Per-Client Accuracy, Precision, Recall, and F1-Score."""
    apply_ieee_style()
    gap1_clients = results.get("gap1_clients") or {}
    cm = gap1_clients.get("Label_NonIID") or gap1_clients.get("Multi_NonIID")
    if not cm or not cm.get("per_client"):
        return []

    per_client = cm["per_client"]
    fairness = cm.get("fairness", {})

    names = [c["client_name"].replace("_", "\n") for c in per_client]
    accs = [c["accuracy"] * 100.0 for c in per_client]
    precs = [c["precision_macro"] * 100.0 for c in per_client]
    recs = [c["recall_macro"] * 100.0 for c in per_client]
    f1s = [c["f1_macro"] * 100.0 for c in per_client]

    x = np.arange(len(names))
    w = 0.2

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(x - 1.5 * w, accs, w, label="Accuracy", color=PALETTE["fedavg"])
    b2 = ax.bar(x - 0.5 * w, precs, w, label="Precision (Macro)", color=PALETTE["cyan"])
    b3 = ax.bar(x + 0.5 * w, recs, w, label="Recall (Macro)", color=PALETTE["coordinate_median"])
    b4 = ax.bar(x + 1.5 * w, f1s, w, label="F1-Score (Macro)", color=PALETTE["fedprox"])

    for bar, val in zip(b4, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["fedprox"],
        )

    mean_f1 = fairness.get("mean_f1", 0.0) * 100.0
    jain = fairness.get("jain_fairness_index", 0.0)
    ax.axhline(mean_f1, color=PALETTE["danger"], linestyle="--", linewidth=1.4, label=f"Mean Client F1 ({mean_f1:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title(
        f"Per-Client Detection Performance Under Label Non-IID Split (Jain's Index = {jain:.3f})",
        pad=42,
    )
    ax.legend(ncol=3, bbox_to_anchor=(0.5, 1.01), loc="lower center", fontsize=8.0)
    ax.grid(axis="y", alpha=0.35)
    _add_provenance_footer(fig, "Source: results/gap1_heterogeneity/Label_NonIID/client_metrics.json (Actual Experiment).")
    fig.tight_layout()
    return save_ieee_figure(fig, "federated_learning", "client_performance", base_dir=base_dir)


def generate_noniid_distribution_heatmap(base_dir: Optional[Path] = None) -> List[Path]:
    """D. Non-IID Attack Class Distribution Heatmap across Federated Organizations."""
    apply_ieee_style()
    dist = load_noniid_client_distribution("research_noniid", n_clients=5)
    mat = dist["matrix"]
    if mat.size == 0:
        return []

    class_names = dist["class_names"]
    client_labels = [
        f"Client {c['client_id']}: {c['name']} (n={c['n_samples']:,})"
        for c in dist["clients"]
    ]

    # Row-wise proportions for color intensity, annotated with raw sample counts
    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    prop_mat = (mat / row_sums) * 100.0

    annot = np.empty_like(mat, dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            annot[i, j] = f"{mat[i, j]}" if mat[i, j] > 0 else "0"

    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    sns.heatmap(
        prop_mat,
        ax=ax,
        cmap="YlGnBu",
        annot=annot,
        fmt="s",
        linewidths=0.6,
        linecolor="#E2E8F0",
        cbar_kws={"label": "Within-Client Class Share (%)"},
        annot_kws={"size": 8.0},
    )
    ax.set_xticks(np.arange(len(class_names)) + 0.5)
    ax.set_xticklabels(class_names, rotation=38, ha="right", fontsize=8.3)
    ax.set_yticks(np.arange(len(client_labels)) + 0.5)
    ax.set_yticklabels(client_labels, rotation=0, fontsize=8.5)
    ax.set_xlabel("CICIDS-2017 Traffic / Attack Class")
    ax.set_ylabel("Federated Client / Organization")
    ax.set_title("Non-IID Attack Class Distribution Across Federated Clients (Sample Counts & Shares)")
    _add_provenance_footer(fig, "Source: dataset/processed/federated/research_noniid/client_0..4/y_train.npy (Actual Dataset).")
    fig.tight_layout()
    return save_ieee_figure(fig, "federated_learning", "non_iid_distribution_heatmap", base_dir=base_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Byzantine-Robust Aggregation Comparison
# ─────────────────────────────────────────────────────────────────────────────

def generate_aggregation_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """Generate aggregation_comparison, poisoning_attack_comparison, and aggregation_attack_heatmap."""
    apply_ieee_style()
    bench = results.get("gap2_benchmark")
    if not bench:
        return {}

    out: Dict[str, List[Path]] = {}
    strat_order = ["fedavg", "fedprox", "coordinate_median", "trimmed_mean"]
    strat_labels = {
        "fedavg": "FedAvg",
        "fedprox": "FedProx (μ=0.01)",
        "coordinate_median": "Coord-Median",
        "trimmed_mean": "Trimmed Mean",
    }
    strat_colors = {
        "fedavg": PALETTE["fedavg"],
        "fedprox": PALETTE["fedprox"],
        "coordinate_median": PALETTE["coordinate_median"],
        "trimmed_mean": PALETTE["trimmed_mean"],
    }

    # 1. Grouped Bar Chart: Aggregation Strategies x Attack Scenarios
    matrix_rows = bench.get("aggregation_vs_attack") or []
    if matrix_rows:
        attacks = ["clean", "gradient_scaling", "sign_flip"]
        atk_labels = {
            "clean": "Clean\n(0% Malicious)",
            "gradient_scaling": "Gradient Scaling\n(α=10.0, 20% Mal.)",
            "sign_flip": "Sign Flip\n(20% Malicious)",
        }
        lookup = {(r["strategy"], r["attack"]): r for r in matrix_rows}

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        x = np.arange(len(attacks))
        w = 0.19

        for ax, metric, ylabel, title in [
            (axes[0], "accuracy", "Detection Accuracy (%)", "(a) Accuracy Across Attack Scenarios"),
            (axes[1], "f1_macro", "Macro F1-Score (%)", "(b) Macro F1 Across Attack Scenarios"),
        ]:
            for idx, s in enumerate(strat_order):
                vals = [lookup.get((s, a), {}).get(metric, 0.0) * 100.0 for a in attacks]
                bars = ax.bar(
                    x + (idx - 1.5) * w,
                    vals,
                    w,
                    label=strat_labels[s],
                    color=strat_colors[s],
                )
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() + 1.0,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                    )
            ax.set_xticks(x)
            ax.set_xticklabels([atk_labels[a] for a in attacks], fontsize=8.3)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 108)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.35)
            ax.legend(fontsize=7.8, loc="upper right", ncol=2)

        fig.suptitle(
            "Byzantine-Robust Aggregation Comparison Under Clean & Poisoned Updates",
            fontsize=12.3,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(fig, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Experiment).")
        fig.tight_layout()
        out["aggregation_comparison"] = save_ieee_figure(fig, "aggregation", "aggregation_comparison", base_dir=base_dir)

        # 3. Heatmap: Aggregation Strategy x Attack Scenario (Macro F1 %)
        hm_data = np.array([
            [lookup.get((s, a), {}).get("f1_macro", 0.0) * 100.0 for a in attacks]
            for s in strat_order
        ])
        fig_h, ax_h = plt.subplots(figsize=(7.2, 4.0))
        sns.heatmap(
            hm_data,
            ax=ax_h,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=max(65.0, float(hm_data.max()) + 5.0),
            linewidths=0.8,
            xticklabels=[atk_labels[a] for a in attacks],
            yticklabels=[strat_labels[s] for s in strat_order],
            cbar_kws={"label": "Macro F1-Score (%)"},
        )
        ax_h.set_title("Aggregation Strategy Resilience Matrix (Macro F1 %)")
        ax_h.set_xlabel("Adversarial Scenario")
        ax_h.set_ylabel("Aggregation Strategy")
        _add_provenance_footer(fig_h, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Experiment).")
        fig_h.tight_layout()
        out["aggregation_attack_heatmap"] = save_ieee_figure(
            fig_h, "aggregation", "aggregation_attack_heatmap", base_dir=base_dir
        )

    # 2. Line Chart: Malicious Participation Sweep (0%, 20%, 40%)
    sweep_rows = bench.get("malicious_sweep") or []
    if sweep_rows:
        fig_s, axes_s = plt.subplots(1, 2, figsize=(10.8, 4.3))
        for ax, atk, title in [
            (axes_s[0], "gradient_scaling", "(a) Gradient Scaling Attack (α=10.0)"),
            (axes_s[1], "sign_flip", "(b) Sign Flip Attack (-ΔW)"),
        ]:
            sub = [r for r in sweep_rows if r.get("attack_context") == atk]
            for s in strat_order:
                pts = sorted([r for r in sub if r["strategy"] == s], key=lambda r: r["malicious_frac"])
                if not pts:
                    continue
                xs = [p["malicious_frac"] * 100.0 for p in pts]
                ys = [p["f1_macro"] * 100.0 for p in pts]
                ax.plot(
                    xs,
                    ys,
                    label=strat_labels[s],
                    color=strat_colors[s],
                    marker=METHOD_MARKERS[s],
                    linewidth=2.0,
                    markersize=6,
                )
            ax.set_title(title)
            ax.set_xlabel("Malicious Client Participation (%)")
            ax.set_ylabel("Macro F1-Score (%)")
            ax.set_xticks([0, 20, 40])
            ax.set_ylim(0, max(75.0, max((r["f1_macro"] * 100.0 for r in sweep_rows), default=60.0) + 10.0))
            ax.grid(True, alpha=0.35)
            ax.legend(fontsize=8.0, loc="best")

        fig_s.suptitle(
            "Impact of Increasing Malicious Client Participation on Aggregation Strategies",
            fontsize=12.2,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(fig_s, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Experiment).")
        fig_s.tight_layout()
        out["poisoning_attack_comparison"] = save_ieee_figure(
            fig_s, "aggregation", "poisoning_attack_comparison", base_dir=base_dir
        )

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4. Differential Privacy Trade-Offs (Performance, Fairness, Robustness)
# ─────────────────────────────────────────────────────────────────────────────

def generate_dp_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """
    Generate:
      - privacy_performance_tradeoff (Accuracy & Macro F1 vs Gaussian sigma)
      - privacy_fairness_tradeoff (Jain's Index & Worst-Client F1 vs sigma)
      - privacy_robustness_tradeoff (Defense efficiency under DP noise)
    Explicitly states no formal (epsilon, delta) budget accounting.
    """
    apply_ieee_style()
    bench = results.get("gap2_benchmark") or {}
    dp_rows = bench.get("dp_robustness_fairness") or []
    if not dp_rows:
        return {}

    out: Dict[str, List[Path]] = {}
    configs = [
        ("FedAvg (Clean)", PALETTE["fedavg"], "o", "-"),
        ("FedAvg (GradScale 20%)", PALETTE["danger"], "X", ":"),
        ("Coord-Median (GradScale 20%)", PALETTE["coordinate_median"], "D", "-"),
        ("Trimmed-Mean (GradScale 20%)", PALETTE["trimmed_mean"], "v", "--"),
    ]

    # 1. Privacy vs Performance (Accuracy & Macro F1)
    fig1, axes1 = plt.subplots(1, 2, figsize=(10.6, 4.3))
    clean_rows = sorted([r for r in dp_rows if r["config_label"] == "FedAvg (Clean)"], key=lambda r: r["dp_sigma"])
    if clean_rows:
        sig_labels = [str(r["dp_sigma"]) for r in clean_rows]
        xs = np.arange(len(sig_labels))
        accs = [r["accuracy"] * 100.0 for r in clean_rows]
        f1s = [r["f1_macro"] * 100.0 for r in clean_rows]

        axes1[0].plot(xs, accs, "o-", color=PALETTE["fedavg"], linewidth=2.2, markersize=6.5, label="Accuracy")
        for xi, yi in zip(xs, accs):
            axes1[0].annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.0)
        axes1[0].set_title("(a) Detection Accuracy vs. Noise Multiplier σ")
        axes1[0].set_xticks(xs)
        axes1[0].set_xticklabels(sig_labels)
        axes1[0].set_xlabel("Gaussian Noise Multiplier σ (Update Clipping C=1.0)")
        axes1[0].set_ylabel("Accuracy (%)")
        axes1[0].set_ylim(0, 105)
        axes1[0].grid(True, alpha=0.35)

        axes1[1].plot(xs, f1s, "s-", color=PALETTE["coordinate_median"], linewidth=2.2, markersize=6.5, label="Macro F1")
        for xi, yi in zip(xs, f1s):
            axes1[1].annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.0)
        axes1[1].set_title("(b) Macro F1-Score vs. Noise Multiplier σ")
        axes1[1].set_xticks(xs)
        axes1[1].set_xticklabels(sig_labels)
        axes1[1].set_xlabel("Gaussian Noise Multiplier σ (Update Clipping C=1.0)")
        axes1[1].set_ylabel("Macro F1-Score (%)")
        axes1[1].set_ylim(0, 105)
        axes1[1].grid(True, alpha=0.35)

        fig1.suptitle(
            "Privacy–Utility Trade-off: Update-Level Gaussian Noise (No Formal (ε, δ) Accounting)",
            fontsize=11.6,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(
            fig1,
            "Note: Update-level L2 clipping (C=1.0) + N(0, (σC)²) noise; formal (ε, δ)-DP budget not computed. Source: aggregation_benchmark.json.",
        )
        fig1.tight_layout()
        out["privacy_performance_tradeoff"] = save_ieee_figure(
            fig1, "differential_privacy", "privacy_performance_tradeoff", base_dir=base_dir
        )

    # 2. Privacy vs Fairness (Jain's Index & Worst-Client F1)
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.8, 4.3))
    for label, color, marker, ls in configs:
        sub = sorted([r for r in dp_rows if r["config_label"] == label], key=lambda r: r["dp_sigma"])
        if not sub:
            continue
        xs = np.arange(len(sub))
        sig_labels = [str(r["dp_sigma"]) for r in sub]
        jains = [r["jain_fairness_index"] for r in sub]
        wf1s = [r["worst_client_f1"] * 100.0 for r in sub]
        axes2[0].plot(xs, jains, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)
        axes2[1].plot(xs, wf1s, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)

    for ax, ylabel, title, ylim in [
        (axes2[0], "Jain's Fairness Index [0, 1]", "(a) Client Fairness Under DP Noise", (0, 1.08)),
        (axes2[1], "Worst-Client Macro F1 (%)", "(b) Worst-Client Performance Under DP Noise", (0, 100)),
    ]:
        if clean_rows:
            ax.set_xticks(np.arange(len(clean_rows)))
            ax.set_xticklabels([str(r["dp_sigma"]) for r in clean_rows])
        ax.set_xlabel("Gaussian Noise Multiplier σ (C=1.0)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7.6, loc="best")

    fig2.suptitle(
        "Effect of Update-Level DP Noise on Client Fairness & Worst-Organization Performance",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    _add_provenance_footer(fig2, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Experiment).")
    fig2.tight_layout()
    out["privacy_fairness_tradeoff"] = save_ieee_figure(
        fig2, "differential_privacy", "privacy_fairness_tradeoff", base_dir=base_dir
    )

    # 3. Privacy vs Robustness (Defense Efficiency under DP Noise)
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.8, 4.3))
    for label, color, marker, ls in configs:
        sub = sorted([r for r in dp_rows if r["config_label"] == label], key=lambda r: r["dp_sigma"])
        if not sub:
            continue
        xs = np.arange(len(sub))
        accs = [r["accuracy"] * 100.0 for r in sub]
        f1s = [r["f1_macro"] * 100.0 for r in sub]
        axes3[0].plot(xs, accs, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)
        axes3[1].plot(xs, f1s, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)

    for ax, ylabel, title in [
        (axes3[0], "Detection Accuracy (%)", "(a) Accuracy: Defense Efficiency Under DP"),
        (axes3[1], "Macro F1-Score (%)", "(b) Macro F1: Defense Efficiency Under DP"),
    ]:
        if clean_rows:
            ax.set_xticks(np.arange(len(clean_rows)))
            ax.set_xticklabels([str(r["dp_sigma"]) for r in clean_rows])
        ax.set_xlabel("Gaussian Noise Multiplier σ (C=1.0, No Formal ε)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7.6, loc="best")

    fig3.suptitle(
        "Byzantine Defense Efficiency Under Combined Differential Privacy Noise & Gradient Scaling",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    _add_provenance_footer(fig3, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Experiment).")
    fig3.tight_layout()
    out["privacy_robustness_tradeoff"] = save_ieee_figure(
        fig3, "differential_privacy", "privacy_robustness_tradeoff", base_dir=base_dir
    )

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 5. Zero-Day Attack Detection (LOAA)
# ─────────────────────────────────────────────────────────────────────────────

def generate_zero_day_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """
    Generate:
      - zero_day_detection: Known F1 vs Binary Zero-Day Detection Recall (non-BENIGN)
      - zero_day_predicted_as: Breakdown of which known classes unseen attacks map to
    """
    apply_ieee_style()
    reports = results.get("gap4_reports") or {}
    if not reports:
        return {}

    out: Dict[str, List[Path]] = {}
    keys = sorted(reports.keys())
    labels = [
        k.replace("_holdout_10", "\n(Holdout: PortScan)").replace("_holdout_4", "\n(Holdout: DoS Hulk)").replace("_", " ")
        for k in keys
    ]
    known_acc = [reports[k]["known_attacks"]["accuracy"] * 100.0 for k in keys]
    known_f1 = [reports[k]["known_attacks"]["f1_macro"] * 100.0 for k in keys]
    zd_recall = [reports[k]["zero_day"]["zeroday_recall"] * 100.0 for k in keys]
    zd_miss = [reports[k]["zero_day"]["zeroday_miss_rate"] * 100.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    b1 = ax.bar(x - 1.5 * w, known_acc, w, label="Known-Class Accuracy (%)", color=PALETTE["fedavg"])
    b2 = ax.bar(x - 0.5 * w, known_f1, w, label="Known-Class Macro F1 (%)", color=PALETTE["fedprox"])
    b3 = ax.bar(x + 0.5 * w, zd_recall, w, label="Zero-Day Flagged as Attack (%)", color=PALETTE["coordinate_median"])
    b4 = ax.bar(x + 1.5 * w, zd_miss, w, label="Zero-Day Missed as BENIGN (%)", color=PALETTE["danger"])

    for bars in (b1, b2, b3, b4):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 112)
    ax.set_title(
        "Leave-One-Attack-Out (LOAO) Zero-Day Evaluation: Known Multi-Class vs. Binary Attack Flagging",
        pad=34,
    )
    ax.legend(ncol=2, bbox_to_anchor=(0.5, 1.01), loc="lower center", fontsize=8.0)
    ax.grid(axis="y", alpha=0.35)
    _add_provenance_footer(
        fig,
        "Note: Model has no trained output neuron for the held-out class; Zero-Day Detection = non-BENIGN prediction rate. Source: results/gap4_zero_day/.",
    )
    fig.tight_layout()
    out["zero_day_detection"] = save_ieee_figure(fig, "zero_day", "zero_day_detection", base_dir=base_dir)

    # Predicted-as breakdown for first two representative runs (e.g. PortScan FedAvg & DoS Hulk FedAvg)
    _, rev_lm, _ = load_label_and_feature_metadata()
    rep_keys = [k for k in keys if "E9_FedAvg" in k][:2] or keys[:2]
    if rep_keys:
        fig2, axes2 = plt.subplots(1, len(rep_keys), figsize=(5.4 * len(rep_keys), 4.2))
        if len(rep_keys) == 1:
            axes2 = [axes2]
        for ax2, rk in zip(axes2, rep_keys):
            zd_info = reports[rk]["zero_day"]
            unseen_name = zd_info.get("unseen_class_name", "Held-out")
            pred_dist = zd_info.get("predicted_as_distribution", {})
            # Remap indices Note: zero_day_split remaps known classes sequentially!
            items = sorted(pred_dist.items(), key=lambda kv: kv[1], reverse=True)
            cls_lbls = [
                f"BENIGN (Missed)" if str(c) == "0" else f"Known Attack Idx {c}"
                for c, _ in items
            ]
            cnts = [v for _, v in items]
            bar_cols = [PALETTE["danger"] if str(c) == "0" else PALETTE["coordinate_median"] for c, _ in items]
            ax2.barh(range(len(cls_lbls)), cnts, color=bar_cols)
            ax2.set_yticks(range(len(cls_lbls)))
            ax2.set_yticklabels(cls_lbls, fontsize=8.2)
            ax2.invert_yaxis()
            ax2.set_xlabel("Zero-Day Test Samples")
            ax2.set_title(f"Held-Out '{unseen_name}' Mapping\n(Recall={zd_info['zeroday_recall']*100:.1f}%)")
            ax2.grid(axis="x", alpha=0.35)
            for idx_b, cval in enumerate(cnts):
                ax2.text(cval + 0.5, idx_b, str(cval), va="center", fontsize=8.0, fontweight="bold")

        fig2.suptitle(
            "How Unseen Zero-Day Samples Are Mapped Across Known Output Classes",
            fontsize=11.8,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(fig2, "Red = misclassified as BENIGN (missed); Green = flagged as a known attack class. Source: results/gap4_zero_day/.")
        fig2.tight_layout()
        out["zero_day_predicted_as"] = save_ieee_figure(fig2, "zero_day", "zero_day_predicted_as", base_dir=base_dir)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 6. Concept Drift Analysis
# ─────────────────────────────────────────────────────────────────────────────

def generate_concept_drift_figure(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> List[Path]:
    """Temporal concept drift timeline (FedAvg vs FedProx) + pre/post drift comparison."""
    apply_ieee_style()
    runs = results.get("gap5_runs") or {}
    e11 = (runs.get("E11_FedAvg_drift") or {}).get("rounds") or []
    e12 = (runs.get("E12_FedProx_drift") or {}).get("rounds") or []
    if not (e11 or e12):
        return []

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    if e11:
        r11 = [r["round"] for r in e11]
        f11 = [r["f1_macro"] * 100.0 for r in e11]
        ax.plot(r11, f11, "o-", color=PALETTE["fedavg"], linewidth=2.2, markersize=6, label="FedAvg (Macro F1)")
    if e12:
        r12 = [r["round"] for r in e12]
        f12 = [r["f1_macro"] * 100.0 for r in e12]
        ax.plot(r12, f12, "s--", color=PALETTE["fedprox"], linewidth=2.2, markersize=6, label="FedProx (Macro F1)")

    # Shade temporal periods & mark drift transitions
    ref_rows = e11 or e12
    period_colors = {1: "#10B981", 2: "#F59E0B", 3: "#8B5CF6"}
    period_names = {1: "P1: BruteForce", 2: "P2: DoS", 3: "P3: Web/Scan/DDoS"}
    prev_p = None
    for row in ref_rows:
        p = row["period"]
        rnd = row["round"]
        ax.axvspan(rnd - 0.5, rnd + 0.5, color=period_colors.get(p, "#94A3B8"), alpha=0.09)
        if prev_p is not None and p != prev_p:
            ax.axvline(rnd - 0.5, color=PALETTE["danger"], linestyle="--", linewidth=1.6)
            ax.text(rnd - 0.45, 92, f"Drift→P{p}", color=PALETTE["danger"], fontsize=8.0, fontweight="bold")
        prev_p = p

    from matplotlib.patches import Patch
    handles, lbls = ax.get_legend_handles_labels()
    for p in sorted({r["period"] for r in ref_rows}):
        handles.append(Patch(facecolor=period_colors.get(p, "#94A3B8"), alpha=0.25, label=period_names.get(p, f"P{p}")))
    ax.legend(handles=handles, fontsize=7.4, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3)
    ax.set_title("(a) Macro F1 Progression Across Temporal Traffic Periods", pad=34)
    ax.set_xlabel("Federated Communication Round")
    ax.set_ylabel("Global Test Macro F1-Score (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.35)

    # Panel (b): Per-Period Mean Macro F1 Comparison
    ax_b = axes[1]
    periods_sorted = sorted({r["period"] for r in ref_rows})
    x = np.arange(len(periods_sorted))
    w = 0.34
    if e11:
        p11 = [np.mean([r["f1_macro"] * 100.0 for r in e11 if r["period"] == p]) for p in periods_sorted]
        b1 = ax_b.bar(x - w / 2, p11, w, label="FedAvg", color=PALETTE["fedavg"])
        for b, v in zip(b1, p11):
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    if e12:
        p12 = [np.mean([r["f1_macro"] * 100.0 for r in e12 if r["period"] == p]) for p in periods_sorted]
        b2 = ax_b.bar(x + w / 2, p12, w, label="FedProx", color=PALETTE["fedprox"])
        for b, v in zip(b2, p12):
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([period_names.get(p, f"P{p}") for p in periods_sorted], fontsize=8.3)
    ax_b.set_ylabel("Mean Period Macro F1 (%)")
    ax_b.set_ylim(0, 102)
    ax_b.set_title("(b) Period-Wise Mean Macro F1")
    ax_b.legend(fontsize=8.0)
    ax_b.grid(axis="y", alpha=0.35)

    fig.suptitle(
        "Concept Drift Analysis Across CICIDS-2017 Temporal Traffic Eras",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    _add_provenance_footer(fig, "Source: results/gap5_concept_drift/E11_FedAvg_drift & E12_FedProx_drift (Actual Experiment).")
    fig.tight_layout()
    return save_ieee_figure(fig, "concept_drift", "concept_drift_analysis", base_dir=base_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Explainable AI (Feature Importance, SHAP Summary, Privacy Stability)
# ─────────────────────────────────────────────────────────────────────────────

def generate_explainability_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """Generate feature_importance, shap_summary, and explanation_stability."""
    apply_ieee_style()
    out: Dict[str, List[Path]] = {}

    rf_imp = results.get("gap6_rf_imp")
    fl_imp = results.get("gap6_fl_imp")
    agree = results.get("gap6_rf_fl_agree") or {}

    if fl_imp or rf_imp:
        n_panels = int(bool(rf_imp)) + int(bool(fl_imp))
        fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.8))
        if n_panels == 1:
            axes = [axes]

        idx_ax = 0
        if rf_imp:
            ranked = rf_imp["ranked"][:10]
            names = [r["feature"] for r in reversed(ranked)]
            vals = [r.get("importance", 0.0) for r in reversed(ranked)]
            axes[idx_ax].barh(range(len(names)), vals, color=PALETTE["centralized"], alpha=0.9)
            axes[idx_ax].set_yticks(range(len(names)))
            axes[idx_ax].set_yticklabels(names, fontsize=8.3)
            axes[idx_ax].set_xlabel("MDI Importance Score")
            axes[idx_ax].set_title("(a) Centralized RF Top-10 Features")
            axes[idx_ax].grid(axis="x", alpha=0.35)
            idx_ax += 1

        if fl_imp:
            ranked = fl_imp["ranked"][:10]
            names = [r["feature"] for r in reversed(ranked)]
            vals = [r.get("importance_mean", 0.0) for r in reversed(ranked)]
            stds = [r.get("importance_std", 0.0) for r in reversed(ranked)]
            axes[idx_ax].barh(
                range(len(names)),
                vals,
                xerr=stds if any(s > 0 for s in stds) else None,
                color=PALETTE["fedavg"],
                alpha=0.9,
                capsize=3,
            )
            axes[idx_ax].set_yticks(range(len(names)))
            axes[idx_ax].set_yticklabels(names, fontsize=8.3)
            axes[idx_ax].set_xlabel("Permutation Importance (Δ Macro F1)")
            axes[idx_ax].set_title("(b) Federated MLP Top-10 Features (No DP)")
            axes[idx_ax].grid(axis="x", alpha=0.35)

        agree_txt = ""
        if agree:
            agree_txt = f"  |  RF-vs-FL Jaccard={agree.get('jaccard_topk', 0):.2f}, Spearman ρ={agree.get('spearman_rho', 0):.2f}"
        fig.suptitle(f"Top-10 Network Flow Features for Intrusion Detection{agree_txt}", fontsize=11.5, fontweight="bold", y=1.02)
        _add_provenance_footer(fig, "Source: results/gap6_explainability/E13_no_dp/ (Actual Experiment).")
        fig.tight_layout()
        out["feature_importance"] = save_ieee_figure(fig, "explainability", "feature_importance", base_dir=base_dir)

    # SHAP Summary Figure
    shap_data = results.get("gap6_shap")
    if shap_data and shap_data.get("ranked"):
        ranked_s = shap_data["ranked"][:10]
        feat_names = [r["feature"] for r in reversed(ranked_s)]
        mean_abs = [r["mean_abs_shap"] for r in reversed(ranked_s)]
        sample_vals = shap_data.get("sample_values", {})
        feat_vals = shap_data.get("feature_values", {})

        fig_s, axes_s = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
        axes_s[0].barh(range(len(feat_names)), mean_abs, color=PALETTE["fedprox"], alpha=0.9)
        axes_s[0].set_yticks(range(len(feat_names)))
        axes_s[0].set_yticklabels(feat_names, fontsize=8.3)
        axes_s[0].set_xlabel("Mean |SHAP Value|")
        axes_s[0].set_title("(a) Mean Absolute SHAP Impact")
        axes_s[0].grid(axis="x", alpha=0.35)

        # Beeswarm-style scatter on panel (b)
        rng = np.random.default_rng(42)
        for row_i, fname in enumerate(feat_names):
            svs = np.array(sample_vals.get(fname, []), dtype=float)
            fvs = np.array(feat_vals.get(fname, []), dtype=float)
            if len(svs) == 0:
                continue
            jitter = rng.uniform(-0.22, 0.22, size=len(svs))
            sc = axes_s[1].scatter(
                svs,
                np.full_like(svs, row_i, dtype=float) + jitter,
                c=fvs,
                cmap="coolwarm",
                s=16,
                alpha=0.75,
                edgecolors="none",
            )
        axes_s[1].axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0)
        axes_s[1].set_yticks(range(len(feat_names)))
        axes_s[1].set_yticklabels([])
        axes_s[1].set_xlabel("SHAP Value (Impact on Attack vs. BENIGN Output)")
        axes_s[1].set_title(f"(b) Per-Sample SHAP Distribution (n={shap_data.get('n_samples', 0)})")
        axes_s[1].grid(axis="x", alpha=0.35)
        if "sc" in locals():
            cbar = fig_s.colorbar(sc, ax=axes_s[1], fraction=0.035, pad=0.03)
            cbar.set_label("Normalized Feature Value", fontsize=8.5)

        fig_s.suptitle("SHAP Feature Attribution Summary (Centralized RF TreeExplainer)", fontsize=12.0, fontweight="bold", y=1.02)
        _add_provenance_footer(fig_s, "Source: results/gap6_explainability/E13_no_dp/shap_summary.json (Actual TreeExplainer Output).")
        fig_s.tight_layout()
        out["shap_summary"] = save_ieee_figure(fig_s, "explainability", "shap_summary", base_dir=base_dir)

    # Explanation Stability under DP Noise
    stab = results.get("gap6_summary") or results.get("gap6_stability")
    if stab:
        stab_sorted = sorted(stab, key=lambda r: r["sigma"])
        sig_lbls = [str(r["sigma"]) for r in stab_sorted]
        xs = np.arange(len(sig_lbls))
        jacc = [r["jaccard_topk"] for r in stab_sorted]
        rho = [r["spearman_rho"] for r in stab_sorted]
        cos = [r["cosine_similarity"] for r in stab_sorted]

        fig_st, ax_st = plt.subplots(figsize=(7.8, 4.3))
        ax_st.plot(xs, jacc, "o-", color=PALETTE["fedavg"], linewidth=2.2, label="Top-K Jaccard Agreement")
        ax_st.plot(xs, rho, "s--", color=PALETTE["coordinate_median"], linewidth=2.2, label="Spearman Rank ρ")
        ax_st.plot(xs, cos, "^:", color=PALETTE["fedprox"], linewidth=2.2, label="Cosine Similarity")
        ax_st.set_xticks(xs)
        ax_st.set_xticklabels(sig_lbls)
        ax_st.set_xlabel("Gaussian Noise Multiplier σ (vs. σ=0.0 Baseline)")
        ax_st.set_ylabel("Explanation Stability Metric")
        ax_st.set_ylim(-0.2, 1.08)
        ax_st.set_title("Privacy–Explainability Trade-Off: Feature Attribution Stability Under DP Noise")
        ax_st.legend(fontsize=8.3, loc="best")
        ax_st.grid(True, alpha=0.35)
        _add_provenance_footer(fig_st, "Source: results/gap6_explainability/explainability_summary.json (Actual Experiment).")
        fig_st.tight_layout()
        out["explanation_stability"] = save_ieee_figure(fig_st, "explainability", "explanation_stability", base_dir=base_dir)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 8. Client Fairness & Heterogeneity
# ─────────────────────────────────────────────────────────────────────────────

def generate_fairness_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """Generate client_fairness and heterogeneity_fairness."""
    apply_ieee_style()
    out: Dict[str, List[Path]] = {}
    gap1_summary = results.get("gap1_summary") or {}
    gap1_clients = results.get("gap1_clients") or {}

    if gap1_summary:
        order = [k for k in ["IID", "Label_NonIID", "Feature_NonIID", "Qty_NonIID", "Multi_NonIID"] if k in gap1_summary]
        labels = [k.replace("_", "\n") for k in order]
        gf1 = [gap1_summary[k].get("f1_macro_mean", 0.0) * 100.0 for k in order]
        wf1 = [gap1_summary[k].get("worst_client_f1_mean", 0.0) * 100.0 for k in order]
        jain = [gap1_summary[k].get("jain_index_mean", 0.0) for k in order]

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
        x = np.arange(len(order))
        w = 0.34
        b1 = axes[0].bar(x - w / 2, gf1, w, label="Global Macro F1 (%)", color=PALETTE["fedavg"])
        b2 = axes[0].bar(x + w / 2, wf1, w, label="Worst-Client F1 (%)", color=PALETTE["danger"])
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=8.3)
        axes[0].set_ylabel("Macro F1-Score (%)")
        axes[0].set_ylim(0, 112)
        axes[0].set_title("(a) Global vs. Worst-Client F1 Across Heterogeneity", pad=26)
        axes[0].legend(fontsize=8.0, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2)
        axes[0].grid(axis="y", alpha=0.35)

        b3 = axes[1].bar(x, jain, 0.52, color=PALETTE["coordinate_median"], alpha=0.9)
        for b, v in zip(b3, jain):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, fontsize=8.3)
        axes[1].set_ylabel("Jain's Fairness Index [0, 1]")
        axes[1].set_ylim(0, 1.12)
        axes[1].set_title("(b) Client Fairness Across Heterogeneity Dimensions")
        axes[1].grid(axis="y", alpha=0.35)

        fig.suptitle(
            "Impact of Multi-Dimensional Heterogeneity on Detection Performance & Fairness",
            fontsize=12.0,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(fig, "Source: results/gap1_heterogeneity/heterogeneity_comparison.json (Actual Experiment).")
        fig.tight_layout()
        out["heterogeneity_fairness"] = save_ieee_figure(fig, "fairness", "heterogeneity_fairness", base_dir=base_dir)

    # Per-client F1 comparison across IID vs Label_NonIID vs Multi_NonIID
    compare_exps = [k for k in ["IID", "Label_NonIID", "Multi_NonIID"] if k in gap1_clients]
    if compare_exps:
        fig_c, ax_c = plt.subplots(figsize=(9.2, 4.4))
        n_cli = max(len(gap1_clients[e]["per_client"]) for e in compare_exps)
        x = np.arange(n_cli)
        w = 0.25
        exp_colors = {"IID": PALETTE["coordinate_median"], "Label_NonIID": PALETTE["fedavg"], "Multi_NonIID": PALETTE["fedprox"]}
        for idx, exp in enumerate(compare_exps):
            per_c = gap1_clients[exp]["per_client"]
            vals = [c["f1_macro"] * 100.0 for c in per_c]
            bars = ax_c.bar(x + (idx - 1) * w, vals, w, label=exp.replace("_", " "), color=exp_colors.get(exp, PALETTE["cyan"]))
            for b, v in zip(bars, vals):
                ax_c.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", fontsize=7.0, fontweight="bold")
        ax_c.set_xticks(x)
        ax_c.set_xticklabels([f"Client {i}" for i in range(n_cli)], fontsize=8.8)
        ax_c.set_ylabel("Client Macro F1-Score (%)")
        ax_c.set_ylim(0, 108)
        ax_c.set_title("Per-Client Macro F1 Disparity: IID vs. Label Non-IID vs. Multi-Dimensional Non-IID")
        ax_c.legend(fontsize=8.3)
        ax_c.grid(axis="y", alpha=0.35)
        _add_provenance_footer(fig_c, "Source: results/gap1_heterogeneity/*/client_metrics.json (Actual Experiment).")
        fig_c.tight_layout()
        out["client_fairness"] = save_ieee_figure(fig_c, "fairness", "client_fairness", base_dir=base_dir)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 9. Communication Overhead & Computational Cost
# ─────────────────────────────────────────────────────────────────────────────

def generate_cost_figures(
    results: Dict[str, Any], base_dir: Optional[Path] = None
) -> Dict[str, List[Path]]:
    """
    Generate communication_overhead and computational_cost figures.
    Clearly states simulated in-memory parameter exchange (no network latency modeled).
    """
    apply_ieee_style()
    out: Dict[str, List[Path]] = {}
    bench = results.get("gap2_benchmark") or {}
    matrix_rows = bench.get("aggregation_vs_attack") or []

    # Cumulative communication overhead over rounds (from fl_iid, fl_noniid, fl_fedprox)
    iid_r = results.get("fl_iid_rounds") or []
    noniid_r = results.get("fl_noniid_rounds") or []
    fedprox_r = results.get("fl_fedprox_rounds") or []
    clean_bench = [r for r in matrix_rows if r.get("attack") == "clean"]

    if iid_r or fedprox_r or clean_bench:
        fig_cm, axes_cm = plt.subplots(1, 2, figsize=(10.6, 4.3))
        if iid_r and "comm_bytes_round" in iid_r[0]:
            xs = [r["round"] for r in iid_r]
            cum_mb = np.cumsum([r["comm_bytes_round"] / 1e6 for r in iid_r])
            axes_cm[0].plot(xs, cum_mb, "o-", color=PALETTE["coordinate_median"], linewidth=2.2, label="FL IID (FedAvg)")
        if fedprox_r and "comm_bytes_round" in fedprox_r[0]:
            xs = [r["round"] for r in fedprox_r]
            cum_mb = np.cumsum([r["comm_bytes_round"] / 1e6 for r in fedprox_r])
            axes_cm[0].plot(xs, cum_mb, "s--", color=PALETTE["fedprox"], linewidth=2.2, label="FL Non-IID (FedProx)")
        axes_cm[0].set_title("(a) Cumulative Simulated Parameter Traffic")
        axes_cm[0].set_xlabel("Communication Round")
        axes_cm[0].set_ylabel("Cumulative Simulated Volume (MB)")
        axes_cm[0].grid(True, alpha=0.35)
        axes_cm[0].legend(fontsize=8.2)

        if clean_bench:
            strat_names = [r["strategy"].replace("_", "\n") for r in clean_bench]
            comm_mbs = [r["total_comm_mb"] for r in clean_bench]
            upd_kb = clean_bench[0]["model_update_bytes"] / 1e3
            bars = axes_cm[1].bar(range(len(strat_names)), comm_mbs, color=PALETTE["fedavg"], alpha=0.88)
            for b, v in zip(bars, comm_mbs):
                axes_cm[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f} MB", ha="center", fontsize=8.0, fontweight="bold")
            axes_cm[1].set_xticks(range(len(strat_names)))
            axes_cm[1].set_xticklabels(strat_names, fontsize=8.3)
            axes_cm[1].set_ylabel("Total Simulated Exchange (MB)")
            axes_cm[1].set_ylim(0, max(comm_mbs) * 1.2)
            axes_cm[1].set_title(f"(b) Total Exchange ({clean_bench[0]['n_rounds']} Rnds, Model={upd_kb:.1f} KB)")
            axes_cm[1].grid(axis="y", alpha=0.35)

        fig_cm.suptitle(
            "Communication Overhead (Simulated In-Memory Parameter Exchange, 100% Participation)",
            fontsize=11.6,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(
            fig_cm,
            "Note: Measured via weight_bytes() = 2 × N_clients × model_bytes per round in-memory; network bandwidth/latency not simulated.",
        )
        fig_cm.tight_layout()
        out["communication_overhead"] = save_ieee_figure(
            fig_cm, "computational_cost", "communication_overhead", base_dir=base_dir
        )

    if clean_bench:
        strat_names = [r["strategy"].replace("_", "\n") for r in clean_bench]
        cli_t = [r["mean_client_train_time_s"] for r in clean_bench]
        agg_ms = [r["mean_aggregation_time_s"] * 1000.0 for r in clean_bench]
        tot_t = [r["total_fl_time_s"] for r in clean_bench]

        fig_ct, axes_ct = plt.subplots(1, 3, figsize=(12.2, 4.1))
        for ax, vals, ylabel, title, fmt, col in [
            (axes_ct[0], cli_t, "Mean Time (s)", "(a) Client Local Training / Rnd", "{:.3f}s", PALETTE["fedavg"]),
            (axes_ct[1], agg_ms, "Mean Time (ms)", "(b) Server Aggregation / Rnd", "{:.2f}ms", PALETTE["coordinate_median"]),
            (axes_ct[2], tot_t, "Total Time (s)", "(c) Total Execution Time", "{:.1f}s", PALETTE["fedprox"]),
        ]:
            bars = ax.bar(range(len(strat_names)), vals, color=col, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, fmt.format(v), ha="center", fontsize=7.8, fontweight="bold")
            ax.set_xticks(range(len(strat_names)))
            ax.set_xticklabels(strat_names, fontsize=8.0)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1.0)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.35)

        fig_ct.suptitle(
            "Computational Cost Comparison Across Aggregation Strategies (5 Clients, CPU)",
            fontsize=12.0,
            fontweight="bold",
            y=1.02,
        )
        _add_provenance_footer(fig_ct, "Source: results/gap2_aggregation_benchmark/aggregation_benchmark.json (Actual Wall-Clock Timing).")
        fig_ct.tight_layout()
        out["computational_cost"] = save_ieee_figure(
            fig_ct, "computational_cost", "computational_cost", base_dir=base_dir
        )

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_ieee_figures(base_dir: Optional[Path] = None) -> Dict[str, List[Path]]:
    """
    Generate all IEEE PNG, PDF, and SVG figures supported by available results.
    Returns mapping of figure_key -> list of exported file paths.
    """
    ensure_figure_dirs(base_dir)
    results = load_all_experimental_results()
    exported: Dict[str, List[Path]] = {}

    exported["federated_architecture"] = generate_architecture_figure(base_dir=base_dir)

    conv = generate_federated_convergence_figure(results, base_dir=base_dir)
    if conv:
        exported["federated_convergence"] = conv

    cperf = generate_client_performance_figure(results, base_dir=base_dir)
    if cperf:
        exported["client_performance"] = cperf

    noniid_hm = generate_noniid_distribution_heatmap(base_dir=base_dir)
    if noniid_hm:
        exported["non_iid_distribution_heatmap"] = noniid_hm

    exported.update(generate_aggregation_figures(results, base_dir=base_dir))
    exported.update(generate_dp_figures(results, base_dir=base_dir))
    exported.update(generate_zero_day_figures(results, base_dir=base_dir))

    drift_p = generate_concept_drift_figure(results, base_dir=base_dir)
    if drift_p:
        exported["concept_drift_analysis"] = drift_p

    exported.update(generate_explainability_figures(results, base_dir=base_dir))
    exported.update(generate_fairness_figures(results, base_dir=base_dir))
    exported.update(generate_cost_figures(results, base_dir=base_dir))

    return exported


if __name__ == "__main__":
    out = generate_all_ieee_figures()
    print("=" * 65)
    print(f"  Exported {len(out)} IEEE research figure sets → {FIGURES_DIR}")
    print("=" * 65)
    for k, paths in out.items():
        print(f"  ✅ {k:<32} ({', '.join(p.suffix for p in paths)})")
