"""
dashboard/visualizations.py
===========================
Interactive Plotly Visualization Module for the Federated-IDS Research Dashboard.

Uses the same IEEE conference palette and typography conventions as
`evaluation/ieee_theme.py` and `evaluation/research_figures.py` so dashboard
charts and exported paper figures are visually and numerically consistent.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Consistent IEEE Color Palette (synchronized with evaluation/ieee_theme.py)
LIGHT_TEMPLATE = "plotly_white"
COLOR_PRIMARY = "#1D4ED8"    # FedAvg / Royal Blue
COLOR_SECONDARY = "#059669"  # Coord-Median / Emerald Green
COLOR_ACCENT = "#D97706"     # Trimmed Mean / Amber
COLOR_DANGER = "#DC2626"     # Poisoned / Drift / Missed
COLOR_PURPLE = "#7C3AED"     # FedProx / Deep Violet
COLOR_CYAN = "#0891B2"       # Teal / Cyan
COLOR_SLATE = "#334155"      # Centralized Baseline / Charcoal
COLOR_MUTED = "#94A3B8"      # Cool Grey

CLIENT_COLORS = ["#1D4ED8", "#059669", "#7C3AED", "#D97706", "#0891B2"]


def apply_clean_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply consistent IEEE light research styling to Plotly figures."""
    fig.update_layout(
        template=LIGHT_TEMPLATE,
        height=height,
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=14, color="#0F172A", family="Inter, Arial, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#E2E8F0",
            zerolinecolor="#CBD5E1",
            tickfont=dict(color="#475569", size=11),
            title_font=dict(color="#0F172A", size=12),
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#E2E8F0",
            zerolinecolor="#CBD5E1",
            tickfont=dict(color="#475569", size=11),
            title_font=dict(color="#0F172A", size=12),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=25, t=60, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10.5, color="#334155"),
            bgcolor="rgba(255,255,255,0.9)",
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Federated Learning & Convergence Charts
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_vs_rounds(
    rounds_data: List[int],
    series_a: List[float],
    series_b: Optional[List[float]] = None,
    centralized_baseline: Optional[float] = None,
    label_a: str = "FL Non-IID (FedAvg)",
    label_b: str = "FL Non-IID (FedProx)",
    series_iid: Optional[List[float]] = None,
    title: str = "Global Test Accuracy Across Rounds",
) -> go.Figure:
    """Plot actual per-round accuracy curves with optional centralized baseline."""
    fig = go.Figure()

    def _pct(vals: List[float]) -> List[float]:
        if not vals:
            return []
        return [v * 100.0 if max(vals) <= 1.0 else v for v in vals]

    all_y: List[float] = []
    if series_iid:
        y_iid = _pct(series_iid)
        all_y.extend(y_iid)
        fig.add_trace(go.Scatter(
            x=rounds_data[:len(y_iid)], y=y_iid,
            mode="lines+markers", name="FL IID (FedAvg)",
            line=dict(color=COLOR_SECONDARY, width=2.5), marker=dict(size=6),
        ))

    y_a = _pct(series_a)
    all_y.extend(y_a)
    fig.add_trace(go.Scatter(
        x=rounds_data[:len(y_a)], y=y_a,
        mode="lines+markers", name=label_a,
        line=dict(color=COLOR_PRIMARY, width=2.5), marker=dict(size=6),
    ))

    if series_b:
        y_b = _pct(series_b)
        all_y.extend(y_b)
        fig.add_trace(go.Scatter(
            x=rounds_data[:len(y_b)], y=y_b,
            mode="lines+markers", name=label_b,
            line=dict(color=COLOR_PURPLE, width=2.5, dash="dash"), marker=dict(size=6),
        ))

    if centralized_baseline is not None:
        cval = centralized_baseline * 100.0 if centralized_baseline <= 1.0 else centralized_baseline
        all_y.append(cval)
        fig.add_hline(
            y=cval,
            line_dash="dot",
            line_color=COLOR_SLATE,
            line_width=2.0,
            annotation_text=f"Centralized RF ({cval:.1f}%)",
            annotation_position="top left",
        )

    min_y = max(0.0, min(all_y) - 6.0) if all_y else 0.0
    max_y = min(102.0, max(all_y) + 6.0) if all_y else 100.0
    fig.update_layout(yaxis=dict(range=[min_y, max_y]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Communication Round", "Accuracy (%)")


def plot_f1_vs_rounds(
    rounds_data: List[int],
    series_a: List[float],
    series_b: Optional[List[float]] = None,
    centralized_baseline: Optional[float] = None,
    label_a: str = "FL Non-IID (FedAvg)",
    label_b: str = "FL Non-IID (FedProx)",
    series_iid: Optional[List[float]] = None,
    title: str = "Macro F1-Score Across Rounds",
) -> go.Figure:
    """Plot actual per-round Macro F1 curves with optional centralized baseline."""
    fig = go.Figure()

    def _pct(vals: List[float]) -> List[float]:
        if not vals:
            return []
        return [v * 100.0 if max(vals) <= 1.0 else v for v in vals]

    all_y: List[float] = []
    if series_iid:
        y_iid = _pct(series_iid)
        all_y.extend(y_iid)
        fig.add_trace(go.Scatter(
            x=rounds_data[:len(y_iid)], y=y_iid,
            mode="lines+markers", name="FL IID (FedAvg)",
            line=dict(color=COLOR_SECONDARY, width=2.5), marker=dict(size=6),
        ))

    y_a = _pct(series_a)
    all_y.extend(y_a)
    fig.add_trace(go.Scatter(
        x=rounds_data[:len(y_a)], y=y_a,
        mode="lines+markers", name=label_a,
        line=dict(color=COLOR_PRIMARY, width=2.5), marker=dict(size=6),
    ))

    if series_b:
        y_b = _pct(series_b)
        all_y.extend(y_b)
        fig.add_trace(go.Scatter(
            x=rounds_data[:len(y_b)], y=y_b,
            mode="lines+markers", name=label_b,
            line=dict(color=COLOR_PURPLE, width=2.5, dash="dash"), marker=dict(size=6),
        ))

    if centralized_baseline is not None:
        cval = centralized_baseline * 100.0 if centralized_baseline <= 1.0 else centralized_baseline
        all_y.append(cval)
        fig.add_hline(
            y=cval,
            line_dash="dot",
            line_color=COLOR_SLATE,
            line_width=2.0,
            annotation_text=f"Centralized RF ({cval:.1f}%)",
            annotation_position="top left",
        )

    min_y = max(0.0, min(all_y) - 6.0) if all_y else 0.0
    max_y = min(102.0, max(all_y) + 6.0) if all_y else 100.0
    fig.update_layout(yaxis=dict(range=[min_y, max_y]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Communication Round", "Macro F1-Score (%)")


def plot_client_performance_bar(
    client_names: List[str],
    accuracy: List[float],
    precision: List[float],
    recall: List[float],
    f1: List[float],
    title: str = "Per-Client Detection Performance",
) -> go.Figure:
    """Grouped bar chart of per-client Accuracy, Precision, Recall, and F1-Score."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=client_names, y=accuracy, name="Accuracy", marker_color=COLOR_PRIMARY))
    fig.add_trace(go.Bar(x=client_names, y=precision, name="Precision (Macro)", marker_color=COLOR_CYAN))
    fig.add_trace(go.Bar(x=client_names, y=recall, name="Recall (Macro)", marker_color=COLOR_SECONDARY))
    fig.add_trace(go.Bar(x=client_names, y=f1, name="F1-Score (Macro)", marker_color=COLOR_PURPLE))
    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.08]))
    return apply_clean_layout(fig, title, "Federated Client", "Score")


def plot_noniid_heatmap(
    matrix: np.ndarray,
    client_labels: List[str],
    class_names: List[str],
    title: str = "Non-IID Attack Class Distribution Across Clients",
) -> go.Figure:
    """Interactive heatmap showing within-client attack proportions and exact counts."""
    row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    props = (matrix / row_sums) * 100.0

    hover = []
    for i in range(len(client_labels)):
        row_h = []
        for j in range(len(class_names)):
            row_h.append(
                f"Client: {client_labels[i]}<br>"
                f"Class: {class_names[j]}<br>"
                f"Samples: {int(matrix[i, j]):,}<br>"
                f"Client Share: {props[i, j]:.1f}%"
            )
        hover.append(row_h)

    fig = go.Figure(data=go.Heatmap(
        z=props,
        x=class_names,
        y=client_labels,
        text=matrix.astype(str),
        texttemplate="%{text}",
        hovertext=hover,
        hoverinfo="text",
        colorscale="YlGnBu",
        colorbar=dict(title="Share (%)"),
    ))
    fig.update_layout(xaxis=dict(tickangle=-35))
    return apply_clean_layout(fig, title, "Traffic / Attack Class", "Client / Organization", height=400)


# ─────────────────────────────────────────────────────────────────────────────
# Attack Detection & Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_attack_donut_chart(
    labels: List[str],
    values: List[float],
    total_samples: int,
    title: str = "Test Set Traffic Class Distribution",
) -> go.Figure:
    """Donut chart of actual traffic class counts."""
    colors = [
        COLOR_SECONDARY, COLOR_PRIMARY, COLOR_ACCENT, COLOR_DANGER,
        COLOR_PURPLE, "#EC4899", COLOR_CYAN, "#64748B",
        "#14B8A6", "#F43F5E", "#3B82F6", "#84CC16", "#A855F7", "#FB923C", "#0EA5E9",
    ]
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.58,
        marker=dict(colors=colors[:len(labels)]),
        textinfo="percent",
        hoverinfo="label+percent+value",
    )])
    fig.update_layout(
        annotations=[dict(
            text=f"<b>{total_samples:,}</b><br><span style='font-size:10px;color:#64748B;'>Test Flows</span>",
            x=0.5, y=0.5, font_size=15, showarrow=False,
        )],
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02, font=dict(size=10)),
    )
    return apply_clean_layout(fig, title, height=390)


def plot_attack_detection_bar(
    class_names: List[str],
    precision: List[float],
    recall: List[float],
    f1: List[float],
    title: str = "Per-Class Detection Performance (Actual Evaluation)",
) -> go.Figure:
    """Per-attack class Precision, Recall, and F1-Score."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=class_names, y=precision, name="Precision", marker_color=COLOR_CYAN))
    fig.add_trace(go.Bar(x=class_names, y=recall, name="Recall", marker_color=COLOR_SECONDARY))
    fig.add_trace(go.Bar(x=class_names, y=f1, name="F1-Score", marker_color=COLOR_PRIMARY))
    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.08]), xaxis=dict(tickangle=-35))
    return apply_clean_layout(fig, title, "Traffic / Attack Class", "Score", height=420)


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Normalized Confusion Matrix Heatmap",
) -> go.Figure:
    """Interactive heatmap of row-normalized Confusion Matrix."""
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    hover_text = [
        [
            f"True: {class_names[i]}<br>Pred: {class_names[j]}<br>Count: {int(cm[i, j])}<br>Rate: {cm_norm[i, j]:.2%}"
            for j in range(len(class_names))
        ]
        for i in range(len(class_names))
    ]
    fig = go.Figure(data=go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        colorscale="Blues",
        hovertext=hover_text,
        hoverinfo="text",
        texttemplate="%{z:.2f}",
        showscale=True,
    ))
    fig.update_layout(xaxis=dict(tickangle=-35))
    return apply_clean_layout(fig, title, "Predicted Label", "True Label", height=540)


# ─────────────────────────────────────────────────────────────────────────────
# Byzantine-Robust Aggregation & Poisoning Comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_aggregation_comparison_bar(
    matrix_rows: List[Dict[str, Any]],
    metric: str = "f1_macro",
    title: str = "Byzantine-Robust Aggregation Comparison (Macro F1 %)",
) -> go.Figure:
    """Grouped bar chart comparing FedAvg, FedProx, Coord-Median, Trimmed Mean."""
    strat_order = ["fedavg", "fedprox", "coordinate_median", "trimmed_mean"]
    strat_labels = {
        "fedavg": "FedAvg",
        "fedprox": "FedProx (μ=0.01)",
        "coordinate_median": "Coord-Median",
        "trimmed_mean": "Trimmed Mean",
    }
    strat_colors = {
        "fedavg": COLOR_PRIMARY,
        "fedprox": COLOR_PURPLE,
        "coordinate_median": COLOR_SECONDARY,
        "trimmed_mean": COLOR_ACCENT,
    }
    attacks = ["clean", "gradient_scaling", "sign_flip"]
    atk_labels = ["Clean (0% Malicious)", "Gradient Scaling (α=10, 20%)", "Sign Flip (20% Malicious)"]
    lookup = {(r["strategy"], r["attack"]): r for r in matrix_rows}

    fig = go.Figure()
    for s in strat_order:
        vals = [lookup.get((s, a), {}).get(metric, 0.0) * 100.0 for a in attacks]
        fig.add_trace(go.Bar(
            x=atk_labels,
            y=vals,
            name=strat_labels[s],
            marker_color=strat_colors[s],
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        ))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 108]))
    return apply_clean_layout(fig, title, "Adversarial Scenario", "Score (%)", height=410)


def plot_malicious_sweep_line(
    sweep_rows: List[Dict[str, Any]],
    attack_context: str = "gradient_scaling",
    title: str = "Performance Under Increasing Malicious Participation",
) -> go.Figure:
    """Line chart showing Macro F1 (%) across 0%, 20%, 40% malicious clients."""
    strat_order = ["fedavg", "fedprox", "coordinate_median", "trimmed_mean"]
    strat_labels = {
        "fedavg": "FedAvg",
        "fedprox": "FedProx",
        "coordinate_median": "Coord-Median",
        "trimmed_mean": "Trimmed Mean",
    }
    strat_colors = {
        "fedavg": COLOR_PRIMARY,
        "fedprox": COLOR_PURPLE,
        "coordinate_median": COLOR_SECONDARY,
        "trimmed_mean": COLOR_ACCENT,
    }
    sub = [r for r in sweep_rows if r.get("attack_context") == attack_context]
    fig = go.Figure()
    for s in strat_order:
        pts = sorted([r for r in sub if r["strategy"] == s], key=lambda r: r["malicious_frac"])
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[p["malicious_frac"] * 100.0 for p in pts],
            y=[p["f1_macro"] * 100.0 for p in pts],
            mode="lines+markers",
            name=strat_labels[s],
            line=dict(color=strat_colors[s], width=2.5),
            marker=dict(size=7),
        ))
    fig.update_layout(xaxis=dict(tickvals=[0, 20, 40]), yaxis=dict(range=[0, 85]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Malicious Client Participation (%)", "Macro F1-Score (%)", height=390)


def plot_aggregation_heatmap(
    matrix_rows: List[Dict[str, Any]],
    title: str = "Aggregation Resilience Heatmap (Macro F1 %)",
) -> go.Figure:
    """Heatmap of aggregation strategies vs attack scenarios."""
    strat_order = ["fedavg", "fedprox", "coordinate_median", "trimmed_mean"]
    strat_labels = ["FedAvg", "FedProx", "Coord-Median", "Trimmed Mean"]
    attacks = ["clean", "gradient_scaling", "sign_flip"]
    atk_labels = ["Clean (0%)", "Gradient Scaling (20%)", "Sign Flip (20%)"]
    lookup = {(r["strategy"], r["attack"]): r for r in matrix_rows}

    z = [[lookup.get((s, a), {}).get("f1_macro", 0.0) * 100.0 for a in attacks] for s in strat_order]
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=atk_labels,
        y=strat_labels,
        colorscale="RdYlGn",
        zmin=0.0,
        zmax=max(65.0, max(max(r) for r in z) + 5.0),
        text=[[f"{v:.2f}%" for v in row] for row in z],
        texttemplate="%{text}",
        colorbar=dict(title="Macro F1 (%)"),
    ))
    return apply_clean_layout(fig, title, "Scenario", "Aggregation Strategy", height=360)


# ─────────────────────────────────────────────────────────────────────────────
# Differential Privacy Trade-offs (Performance, Fairness, Robustness)
# ─────────────────────────────────────────────────────────────────────────────

def plot_privacy_tradeoff(
    sigmas: List[float],
    accuracies: List[float],
    f1_scores: List[float],
    title: str = "Utility vs. Gaussian DP Noise (σ) — No Formal (ε, δ) Accounting",
) -> go.Figure:
    """Utility vs update-level Gaussian DP Noise curve."""
    fig = go.Figure()
    acc_pct = [a * 100.0 if max(accuracies) <= 1.0 else a for a in accuracies]
    f1_pct = [f * 100.0 if max(f1_scores) <= 1.0 else f for f in f1_scores]
    fig.add_trace(go.Scatter(
        x=[str(s) for s in sigmas], y=acc_pct,
        mode="lines+markers", name="Accuracy (%)",
        line=dict(color=COLOR_PRIMARY, width=2.5), marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=[str(s) for s in sigmas], y=f1_pct,
        mode="lines+markers", name="Macro F1-Score (%)",
        line=dict(color=COLOR_SECONDARY, width=2.5, dash="dash"), marker=dict(size=7),
    ))
    fig.update_layout(yaxis=dict(range=[0, 105]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Gaussian Noise Multiplier σ (L2 Clip C=1.0)", "Score (%)")


def plot_privacy_multi_config(
    dp_rows: List[Dict[str, Any]],
    metric: str = "f1_macro",
    ylabel: str = "Macro F1-Score (%)",
    title: str = "Defense Efficiency Under Differential Privacy Noise",
) -> go.Figure:
    """Compare FedAvg Clean, FedAvg Poisoned, Coord-Median, and Trimmed Mean across DP sigma."""
    configs = [
        ("FedAvg (Clean)", COLOR_PRIMARY, "solid"),
        ("FedAvg (GradScale 20%)", COLOR_DANGER, "dot"),
        ("Coord-Median (GradScale 20%)", COLOR_SECONDARY, "solid"),
        ("Trimmed-Mean (GradScale 20%)", COLOR_ACCENT, "dash"),
    ]
    fig = go.Figure()
    is_pct = metric in ("accuracy", "f1_macro", "worst_client_f1")
    for label, color, dash in configs:
        sub = sorted([r for r in dp_rows if r.get("config_label") == label], key=lambda r: r["dp_sigma"])
        if not sub:
            continue
        ys = [r[metric] * 100.0 if is_pct else r[metric] for r in sub]
        fig.add_trace(go.Scatter(
            x=[str(r["dp_sigma"]) for r in sub],
            y=ys,
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=2.5, dash=dash),
            marker=dict(size=7),
        ))
    ylim = [0, 105] if is_pct else [0, 1.08]
    fig.update_layout(yaxis=dict(range=ylim), hovermode="x unified")
    return apply_clean_layout(fig, title, "Gaussian Noise Multiplier σ (No Formal ε)", ylabel, height=400)


# ─────────────────────────────────────────────────────────────────────────────
# Zero-Day, Concept Drift, Heterogeneity, Explainability, Cost
# ─────────────────────────────────────────────────────────────────────────────

def plot_zero_day_comparison(reports: Dict[str, Any], title: str = "Zero-Day LOAO Evaluation") -> go.Figure:
    """Grouped bar chart comparing Known Accuracy/F1 vs Binary Zero-Day Detection Recall & Miss Rate."""
    keys = sorted(reports.keys())
    labels = [
        k.replace("_holdout_10", " (PortScan)").replace("_holdout_4", " (DoS Hulk)").replace("_", " ")
        for k in keys
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels,
        y=[reports[k]["known_attacks"]["accuracy"] * 100.0 for k in keys],
        name="Known Accuracy (%)",
        marker_color=COLOR_PRIMARY,
    ))
    fig.add_trace(go.Bar(
        x=labels,
        y=[reports[k]["known_attacks"]["f1_macro"] * 100.0 for k in keys],
        name="Known Macro F1 (%)",
        marker_color=COLOR_PURPLE,
    ))
    fig.add_trace(go.Bar(
        x=labels,
        y=[reports[k]["zero_day"]["zeroday_recall"] * 100.0 for k in keys],
        name="Zero-Day Flagged as Attack (%)",
        marker_color=COLOR_SECONDARY,
    ))
    fig.add_trace(go.Bar(
        x=labels,
        y=[reports[k]["zero_day"]["zeroday_miss_rate"] * 100.0 for k in keys],
        name="Zero-Day Missed as BENIGN (%)",
        marker_color=COLOR_DANGER,
    ))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 108]))
    return apply_clean_layout(fig, title, "LOAO Holdout Experiment", "Percentage (%)", height=410)


def plot_zero_day_donut(recall_pct: float, unseen_name: str = "Zero-Day") -> go.Figure:
    """Donut chart for binary zero-day detection recall (non-BENIGN flagging)."""
    fig = go.Figure(data=[go.Pie(
        labels=[f"Flagged as Attack ({unseen_name})", "Missed as BENIGN"],
        values=[recall_pct, max(0.0, 100.0 - recall_pct)],
        hole=0.68,
        marker=dict(colors=[COLOR_SECONDARY, "#E2E8F0"]),
        textinfo="none",
        hoverinfo="label+percent",
    )])
    fig.update_layout(
        annotations=[dict(
            text=f"<b>{recall_pct:.1f}%</b><br><span style='font-size:10px;color:#64748B;'>Flagged Non-BENIGN</span>",
            x=0.5, y=0.5, font_size=15, showarrow=False,
        )],
        showlegend=True,
    )
    return apply_clean_layout(fig, f"Zero-Day Binary Flagging ({unseen_name})", height=340)


def plot_concept_drift_real(
    e11_rounds: List[Dict[str, Any]],
    e12_rounds: List[Dict[str, Any]],
    title: str = "Concept Drift Adaptation Across Temporal Eras",
) -> go.Figure:
    """Plot actual FedAvg & FedProx Macro F1 progression with temporal drift boundaries."""
    fig = go.Figure()
    if e11_rounds:
        fig.add_trace(go.Scatter(
            x=[r["round"] for r in e11_rounds],
            y=[r["f1_macro"] * 100.0 for r in e11_rounds],
            mode="lines+markers",
            name="FedAvg (Macro F1)",
            line=dict(color=COLOR_PRIMARY, width=2.5),
            marker=dict(size=7),
        ))
    if e12_rounds:
        fig.add_trace(go.Scatter(
            x=[r["round"] for r in e12_rounds],
            y=[r["f1_macro"] * 100.0 for r in e12_rounds],
            mode="lines+markers",
            name="FedProx (Macro F1)",
            line=dict(color=COLOR_PURPLE, width=2.5, dash="dash"),
            marker=dict(size=7),
        ))

    ref = e11_rounds or e12_rounds
    prev_p = None
    period_colors = {1: "rgba(16,185,129,0.08)", 2: "rgba(245,158,11,0.08)", 3: "rgba(139,92,246,0.08)"}
    for row in ref:
        p = row["period"]
        rnd = row["round"]
        fig.add_vrect(
            x0=rnd - 0.5, x1=rnd + 0.5,
            fillcolor=period_colors.get(p, "rgba(148,163,184,0.08)"),
            line_width=0, layer="below",
        )
        if prev_p is not None and p != prev_p:
            fig.add_vline(
                x=rnd - 0.5, line_dash="dash", line_color=COLOR_DANGER, line_width=2,
                annotation_text=f"Drift → P{p}", annotation_position="top right",
            )
        prev_p = p

    fig.update_layout(yaxis=dict(range=[0, 102]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Communication Round", "Global Macro F1-Score (%)", height=410)


def plot_explainability_bar(
    feature_names: List[str],
    importances: List[float],
    title: str = "Top Feature Attributions",
    xaxis_title: str = "Importance Score",
) -> go.Figure:
    """Horizontal bar chart of ranked feature attributions."""
    names_rev = list(reversed(feature_names))
    vals_rev = list(reversed(importances))
    fig = go.Figure(go.Bar(
        x=vals_rev,
        y=names_rev,
        orientation="h",
        marker_color=COLOR_PRIMARY,
        text=[f"{v:.4f}" for v in vals_rev],
        textposition="outside",
    ))
    max_v = max(vals_rev) if vals_rev else 1.0
    fig.update_layout(xaxis=dict(range=[0, max_v * 1.25]))
    return apply_clean_layout(fig, title, xaxis_title, "", height=400)


def plot_explanation_stability(
    stab_rows: List[Dict[str, Any]],
    title: str = "Explanation Stability Under DP Noise",
) -> go.Figure:
    """Plot Jaccard, Spearman rho, and Cosine similarity across DP sigma."""
    rows = sorted(stab_rows, key=lambda r: r["sigma"])
    xs = [str(r["sigma"]) for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["jaccard_topk"] for r in rows], mode="lines+markers", name="Top-K Jaccard", line=dict(color=COLOR_PRIMARY, width=2.5)))
    fig.add_trace(go.Scatter(x=xs, y=[r["spearman_rho"] for r in rows], mode="lines+markers", name="Spearman ρ", line=dict(color=COLOR_SECONDARY, width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=[r["cosine_similarity"] for r in rows], mode="lines+markers", name="Cosine Similarity", line=dict(color=COLOR_PURPLE, width=2.5, dash="dot")))
    fig.update_layout(yaxis=dict(range=[-0.2, 1.08]), hovermode="x unified")
    return apply_clean_layout(fig, title, "Gaussian Noise Multiplier σ", "Stability Score", height=390)


def plot_heterogeneity_fairness_bar(
    gap1_summary: Dict[str, Any],
    title: str = "Heterogeneity Impact on Global F1, Worst-Client F1, and Jain's Fairness",
) -> go.Figure:
    """Grouped comparison across IID, Label, Feature, Quantity, and Multi-dim Non-IID."""
    order = [k for k in ["IID", "Label_NonIID", "Feature_NonIID", "Qty_NonIID", "Multi_NonIID"] if k in gap1_summary]
    labels = [k.replace("_", " ") for k in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels,
        y=[gap1_summary[k].get("f1_macro_mean", 0.0) for k in order],
        name="Global Macro F1",
        marker_color=COLOR_PRIMARY,
    ))
    fig.add_trace(go.Bar(
        x=labels,
        y=[gap1_summary[k].get("worst_client_f1_mean", 0.0) for k in order],
        name="Worst-Client F1",
        marker_color=COLOR_DANGER,
    ))
    fig.add_trace(go.Bar(
        x=labels,
        y=[gap1_summary[k].get("jain_index_mean", 0.0) for k in order],
        name="Jain's Fairness Index",
        marker_color=COLOR_SECONDARY,
    ))
    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.08]))
    return apply_clean_layout(fig, title, "Data Partitioning Setting", "Score [0, 1]", height=410)


def plot_centralized_vs_fl(
    categories: List[str],
    centralized_scores: List[float],
    fl_iid_scores: List[float],
    fl_noniid_scores: List[float],
    fl_fedprox_scores: Optional[List[float]] = None,
    title: str = "Centralized vs. Federated Baseline Comparison",
) -> go.Figure:
    """Grouped bar chart comparing Centralized RF, FL IID, FL Non-IID, and FedProx."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=categories, y=centralized_scores, name="Centralized RF",
        marker_color=COLOR_SLATE, text=[f"{v:.3f}" for v in centralized_scores], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=categories, y=fl_iid_scores, name="FL IID (FedAvg)",
        marker_color=COLOR_SECONDARY, text=[f"{v:.3f}" for v in fl_iid_scores], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=categories, y=fl_noniid_scores, name="FL Non-IID (FedAvg)",
        marker_color=COLOR_PRIMARY, text=[f"{v:.3f}" for v in fl_noniid_scores], textposition="outside",
    ))
    if fl_fedprox_scores:
        fig.add_trace(go.Bar(
            x=categories, y=fl_fedprox_scores, name="FL Non-IID (FedProx)",
            marker_color=COLOR_PURPLE, text=[f"{v:.3f}" for v in fl_fedprox_scores], textposition="outside",
        ))
    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.12]))
    return apply_clean_layout(fig, title, "Evaluation Metric", "Score", height=410)


def plot_cost_comparison(clean_rows: List[Dict[str, Any]]) -> go.Figure:
    """Two-panel Plotly chart of computational cost and simulated communication volume."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Mean Server Aggregation Time (ms/round)", "Total Execution Time (s) & Simulated Comm (MB)"),
    )
    names = [r["strategy"].replace("_", " ").title() for r in clean_rows]
    agg_ms = [r["mean_aggregation_time_s"] * 1000.0 for r in clean_rows]
    tot_s = [r["total_fl_time_s"] for r in clean_rows]

    fig.add_trace(
        go.Bar(x=names, y=agg_ms, name="Aggregation (ms)", marker_color=COLOR_SECONDARY,
               text=[f"{v:.2f} ms" for v in agg_ms], textposition="outside"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(x=names, y=tot_s, name="Total Time (s)", marker_color=COLOR_PRIMARY,
               text=[f"{v:.1f}s ({r['total_comm_mb']:.1f} MB)" for v, r in zip(tot_s, clean_rows)],
               textposition="outside"),
        row=1, col=2,
    )
    fig.update_layout(showlegend=False)
    return apply_clean_layout(
        fig,
        "Practical Feasibility: Computational Cost & Simulated In-Memory Exchange",
        height=390,
    )
