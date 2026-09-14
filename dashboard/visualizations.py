"""
dashboard/visualizations.py
===========================
Visualization Module for Streamlit Dashboard & Reports.

Provides interactive Plotly chart figures matching research-paper & dashboard standards:
  - Global Model Performance Curves (Accuracy / F1 vs FL Rounds)
  - Attack Type Distribution Donut Chart
  - Client Performance Comparison (F1, Accuracy, Precision, Recall)
  - Concept Drift Detection Timeline (Mon-Fri)
  - Zero-Day Detection Donut Chart
  - Explainability / Top Features Horizontal Bar Chart
  - Centralized vs Federated Comparison
  - Normalized Confusion Matrix Heatmap

Author: Federated-IDS Project
"""

from typing import Dict, List, Optional
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Light Professional Research Palette (Matching Image 3 UI Design)
LIGHT_TEMPLATE = "plotly_white"
COLOR_PRIMARY = "#2563EB"    # Royal Blue
COLOR_SECONDARY = "#10B981"  # Emerald Green
COLOR_ACCENT = "#F59E0B"     # Amber / Orange
COLOR_DANGER = "#EF4444"     # Red
COLOR_PURPLE = "#8B5CF6"     # Purple
COLOR_CYAN = "#06B6D4"       # Cyan
COLOR_SLATE = "#64748B"      # Slate Grey

def apply_clean_layout(fig: go.Figure, title: str = "", xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    """Applies consistent light research styling to Plotly figures."""
    fig.update_layout(
        template=LIGHT_TEMPLATE,
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=14, color="#1E293B", family="Inter, sans-serif")
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#F1F5F9",
            zerolinecolor="#F1F5F9",
            tickfont=dict(color="#64748B", size=10)
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#F1F5F9",
            zerolinecolor="#F1F5F9",
            tickfont=dict(color="#64748B", size=10)
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=30, r=30, t=40, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color="#475569")
        )
    )
    return fig

def plot_accuracy_vs_rounds(
    rounds_data: List[int],
    iid_acc: List[float],
    non_iid_acc: List[float],
    fedprox_acc: Optional[List[float]] = None
) -> go.Figure:
    """Global Model Performance curves across communication rounds."""
    fig = go.Figure()

    y_iid = [v * 100 if max(iid_acc) <= 1.0 else v for v in iid_acc]
    y_noniid = [v * 100 if max(non_iid_acc) <= 1.0 else v for v in non_iid_acc]

    fig.add_trace(go.Scatter(
        x=rounds_data, y=y_iid,
        mode="lines+markers",
        name="Federated (FedAvg)",
        line=dict(color=COLOR_PRIMARY, width=2.5),
        marker=dict(size=6)
    ))

    fig.add_trace(go.Scatter(
        x=rounds_data, y=y_noniid,
        mode="lines+markers",
        name="Federated (FedProx)",
        line=dict(color=COLOR_PURPLE, width=2.5, dash="dash"),
        marker=dict(size=6)
    ))

    if fedprox_acc:
        y_cent = [v * 100 if max(fedprox_acc) <= 1.0 else v for v in fedprox_acc]
        fig.add_trace(go.Scatter(
            x=rounds_data, y=y_cent,
            mode="lines+markers",
            name="Centralized (Baseline)",
            line=dict(color=COLOR_SLATE, width=2, dash="dot"),
            marker=dict(size=6)
        ))

    # Calculate dynamic y-axis range based on values
    all_y = y_iid + y_noniid + (y_cent if fedprox_acc else [])
    min_y = max(0.0, min(all_y) - 5.0) if all_y else 0.0
    max_y = min(100.0, max(all_y) + 5.0) if all_y else 100.0

    fig.update_layout(
        yaxis=dict(title="Accuracy (%)", range=[min_y, max_y]),
        xaxis=dict(title="Communication Rounds"),
        hovermode="x unified"
    )
    return apply_clean_layout(fig, "Global Model Performance")

def plot_f1_vs_rounds(
    rounds_data: List[int],
    iid_f1: List[float],
    non_iid_f1: List[float],
    fedprox_f1: Optional[List[float]] = None
) -> go.Figure:
    """F1 Score vs FL Rounds curve."""
    fig = go.Figure()

    y_iid = [v * 100 if max(iid_f1) <= 1.0 else v for v in iid_f1]
    y_noniid = [v * 100 if max(non_iid_f1) <= 1.0 else v for v in non_iid_f1]

    fig.add_trace(go.Scatter(
        x=rounds_data, y=y_iid,
        mode="lines+markers",
        name="Federated (FedAvg)",
        line=dict(color=COLOR_PRIMARY, width=2.5),
        marker=dict(size=6)
    ))

    fig.add_trace(go.Scatter(
        x=rounds_data, y=y_noniid,
        mode="lines+markers",
        name="Federated (FedProx)",
        line=dict(color=COLOR_PURPLE, width=2.5, dash="dash"),
        marker=dict(size=6)
    ))

    if fedprox_f1:
        y_cent = [v * 100 if max(fedprox_f1) <= 1.0 else v for v in fedprox_f1]
        fig.add_trace(go.Scatter(
            x=rounds_data, y=y_cent,
            mode="lines+markers",
            name="Centralized (Baseline)",
            line=dict(color=COLOR_SLATE, width=2, dash="dot"),
            marker=dict(size=6)
        ))

    all_y = y_iid + y_noniid + (y_cent if fedprox_f1 else [])
    min_y = max(0.0, min(all_y) - 5.0) if all_y else 0.0
    max_y = min(100.0, max(all_y) + 5.0) if all_y else 100.0

    fig.update_layout(yaxis=dict(title="Macro F1-Score (%)", range=[min_y, max_y]), hovermode="x unified")
    return apply_clean_layout(fig, "Macro F1-Score vs. Communication Rounds", "Communication Rounds", "Macro F1 Score (%)")

def plot_attack_donut_chart(
    labels: List[str] = None,
    values: List[float] = None,
    total_detections: int = 12842
) -> go.Figure:
    """Donut chart showing attack type distribution with center total counter."""
    if labels is None:
        labels = ["BENIGN", "DDoS", "PortScan", "Brute Force", "Web Attack", "Botnet", "Infiltration", "Others"]
    if values is None:
        values = [68.4, 8.2, 6.1, 4.7, 3.1, 2.4, 1.8, 5.3]

    colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#06B6D4", "#64748B"]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.6,
        marker=dict(colors=colors),
        textinfo="percent",
        hoverinfo="label+percent+value"
    )])

    fig.update_layout(
        annotations=[dict(
            text=f"<b>{total_detections:,}</b><br><span style='font-size:10px;color:#64748B;'>Detections</span>",
            x=0.5, y=0.5,
            font_size=16,
            showarrow=False,
            font_family="Inter, sans-serif"
        )],
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02)
    )
    return apply_clean_layout(fig, "Attack Type Distribution")

def plot_client_performance_bar(
    client_names: List[str] = None,
    accuracy: List[float] = None,
    precision: List[float] = None,
    recall: List[float] = None,
    f1: List[float] = None
) -> go.Figure:
    """Client performance comparison bar chart across heterogeneous nodes."""
    if client_names is None:
        client_names = ["Client A (Enterprise)", "Client B (IoT)", "Client C (Cloud)", "Client D (Industrial)", "Client E (Research)"]
    if accuracy is None:
        accuracy = [0.94, 0.88, 0.91, 0.89, 0.93]
    if precision is None:
        precision = [0.92, 0.86, 0.89, 0.87, 0.91]
    if recall is None:
        recall = [0.91, 0.84, 0.88, 0.85, 0.90]
    if f1 is None:
        f1 = [0.915, 0.85, 0.885, 0.86, 0.905]

    fig = go.Figure()

    fig.add_trace(go.Bar(x=client_names, y=accuracy, name="Accuracy", marker_color="#3B82F6"))
    fig.add_trace(go.Bar(x=client_names, y=precision, name="Precision", marker_color="#06B6D4"))
    fig.add_trace(go.Bar(x=client_names, y=recall, name="Recall", marker_color="#10B981"))
    fig.add_trace(go.Bar(x=client_names, y=f1, name="F1-Score", marker_color="#8B5CF6"))

    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.05]))
    return apply_clean_layout(fig, "Client Performance Comparison", "", "Metric Score")

def plot_concept_drift_timeline(
    days: List[str] = None,
    client_a_drift: List[float] = None,
    client_b_drift: List[float] = None,
    client_c_drift: List[float] = None,
    client_d_drift: List[float] = None,
    client_e_drift: List[float] = None
) -> go.Figure:
    """Concept drift score timeline with drift alert marker."""
    if days is None:
        days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    if client_a_drift is None:
        client_a_drift = [0.10, 0.22, 0.35, 0.48, 0.70]
    if client_b_drift is None:
        client_b_drift = [0.08, 0.15, 0.25, 0.55, 0.68]
    if client_c_drift is None:
        client_c_drift = [0.12, 0.18, 0.20, 0.22, 0.25]
    if client_d_drift is None:
        client_d_drift = [0.05, 0.12, 0.30, 0.60, 0.72]
    if client_e_drift is None:
        client_e_drift = [0.15, 0.25, 0.40, 0.50, 0.65]

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=days, y=client_a_drift, mode="lines+markers", name="Client A", line=dict(color="#3B82F6")))
    fig.add_trace(go.Scatter(x=days, y=client_b_drift, mode="lines+markers", name="Client B", line=dict(color="#10B981")))
    fig.add_trace(go.Scatter(x=days, y=client_c_drift, mode="lines+markers", name="Client C", line=dict(color="#F59E0B")))
    fig.add_trace(go.Scatter(x=days, y=client_d_drift, mode="lines+markers", name="Client D", line=dict(color="#8B5CF6")))
    fig.add_trace(go.Scatter(x=days, y=client_e_drift, mode="lines+markers", name="Client E", line=dict(color="#EF4444")))

    # Add vertical red line for drift event
    fig.add_vline(x="Thu", line_width=2, line_dash="dash", line_color="#EF4444")
    fig.add_annotation(x="Thu", y=0.85, text="Drift Detected", showarrow=False, font=dict(color="#EF4444", size=10, weight="bold"))

    fig.update_layout(yaxis=dict(title="Drift Score", range=[0.0, 1.0]))
    return apply_clean_layout(fig, "Concept Drift Detection", "Time (Days)")

def plot_explainability_bar(
    feature_names: List[str] = None,
    importances: List[float] = None
) -> go.Figure:
    """Horizontal bar chart showing top SHAP / feature importance attributions."""
    if feature_names is None:
        feature_names = ["Bwd Packet Length Mean", "Fwd Packet Length Mean", "Total Backward Packets", "Total Fwd Packets", "Flow Duration"]
    if importances is None:
        importances = [0.08, 0.10, 0.12, 0.15, 0.18]

    colors = ["#8B5CF6", "#3B82F6", "#10B981", "#F59E0B", "#2563EB"]

    fig = go.Figure(go.Bar(
        x=importances,
        y=feature_names,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.2f}" for v in importances],
        textposition="auto"
    ))

    fig.update_layout(
        xaxis=dict(title="Attribution Score", range=[0, max(importances) * 1.25]),
        margin=dict(l=10, r=20, t=30, b=20)
    )
    return apply_clean_layout(fig, "Explainability (Top Features)")

def plot_zero_day_donut(recall_pct: float = 87.6) -> go.Figure:
    """Donut chart for zero-day detection recall percentage."""
    fig = go.Figure(data=[go.Pie(
        labels=["Detected Zero-Day", "Missed Zero-Day"],
        values=[recall_pct, 100.0 - recall_pct],
        hole=0.7,
        marker=dict(colors=["#10B981", "#E2E8F0"]),
        textinfo="none",
        hoverinfo="label+percent"
    )])

    fig.update_layout(
        annotations=[dict(
            text=f"<b>{recall_pct:.1f}%</b><br><span style='font-size:10px;color:#64748B;'>Zero-Day Recall</span>",
            x=0.5, y=0.5,
            font_size=15,
            showarrow=False,
            font_family="Inter, sans-serif"
        )],
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10)
    )
    return apply_clean_layout(fig, "Zero-Day Detection")

def plot_centralized_vs_fl(
    categories: List[str],
    centralized_scores: List[float],
    fl_iid_scores: List[float],
    fl_noniid_scores: List[float]
) -> go.Figure:
    """Grouped bar chart comparing Centralized Baseline vs FL IID vs FL Non-IID."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=categories, y=centralized_scores,
        name="Centralized (Baseline)",
        marker_color=COLOR_SLATE,
        text=[f"{v:.3f}" for v in centralized_scores], textposition="auto"
    ))

    fig.add_trace(go.Bar(
        x=categories, y=fl_iid_scores,
        name="FL IID (FedAvg)",
        marker_color=COLOR_PRIMARY,
        text=[f"{v:.3f}" for v in fl_iid_scores], textposition="auto"
    ))

    fig.add_trace(go.Bar(
        x=categories, y=fl_noniid_scores,
        name="FL Non-IID (FedProx)",
        marker_color=COLOR_PURPLE,
        text=[f"{v:.3f}" for v in fl_noniid_scores], textposition="auto"
    ))

    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.1]))
    return apply_clean_layout(fig, "Centralized vs. Federated Baseline Comparison", "", "Score")

def plot_iid_vs_noniid_comparison(
    metrics_names: List[str],
    iid_vals: List[float],
    non_iid_vals: List[float],
    fedprox_vals: List[float]
) -> go.Figure:
    """Radar chart comparing IID, Non-IID FedAvg, and Non-IID FedProx."""
    fig = go.Figure()

    categories = metrics_names + [metrics_names[0]]
    r_iid = iid_vals + [iid_vals[0]]
    r_noniid = non_iid_vals + [non_iid_vals[0]]
    r_fedprox = fedprox_vals + [fedprox_vals[0]]

    fig.add_trace(go.Scatterpolar(
        r=r_iid, theta=categories, fill='toself', name='IID FedAvg',
        line=dict(color=COLOR_SECONDARY), fillcolor="rgba(16, 185, 129, 0.15)"
    ))

    fig.add_trace(go.Scatterpolar(
        r=r_noniid, theta=categories, fill='toself', name='Non-IID FedAvg',
        line=dict(color=COLOR_DANGER), fillcolor="rgba(239, 68, 68, 0.15)"
    ))

    fig.add_trace(go.Scatterpolar(
        r=r_fedprox, theta=categories, fill='toself', name='Non-IID FedProx',
        line=dict(color=COLOR_PRIMARY), fillcolor="rgba(37, 99, 235, 0.15)"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1.0], gridcolor="#F1F5F9"),
            angularaxis=dict(gridcolor="#F1F5F9")
        )
    )
    return apply_clean_layout(fig, "Heterogeneity & Non-IID Performance Radar")

def plot_attack_detection_bar(
    class_names: List[str],
    precision: List[float],
    recall: List[float],
    f1: List[float]
) -> go.Figure:
    """Per-attack class detection performance (Precision, Recall, F1)."""
    fig = go.Figure()

    fig.add_trace(go.Bar(x=class_names, y=precision, name="Precision", marker_color=COLOR_CYAN))
    fig.add_trace(go.Bar(x=class_names, y=recall, name="Recall", marker_color=COLOR_SECONDARY))
    fig.add_trace(go.Bar(x=class_names, y=f1, name="F1 Score", marker_color=COLOR_PRIMARY))

    fig.update_layout(barmode="group", yaxis=dict(range=[0.0, 1.05]), xaxis=dict(tickangle=-45))
    return apply_clean_layout(fig, "Attack-Wise Detection Performance Metrics", "Traffic / Attack Class", "Score")

def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_names: List[str]
) -> go.Figure:
    """Interactive heatmap of Confusion Matrix."""
    cm_norm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-12)
    
    hover_text = []
    for i in range(len(class_names)):
        row_hover = []
        for j in range(len(class_names)):
            row_hover.append(f"True: {class_names[i]}<br>Pred: {class_names[j]}<br>Count: {cm[i, j]}<br>Rate: {cm_norm[i, j]:.2%}")
        hover_text.append(row_hover)

    fig = go.Figure(data=go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        colorscale="Blues",
        hoverinfo="text",
        text=hover_text,
        texttemplate="%{z:.2f}",
        showscale=True
    ))

    fig.update_layout(xaxis=dict(tickangle=-45))
    return apply_clean_layout(fig, "Normalized Confusion Matrix Heatmap", "Predicted Label", "True Label")

def plot_traffic_distribution(
    client_names: List[str],
    class_counts: Dict[str, List[int]],
    all_classes: List[str]
) -> go.Figure:
    """Stacked bar chart showing traffic class distribution per client/organization."""
    fig = go.Figure()

    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#8B5CF6", "#EC4899", "#64748B", "#14B8A6", "#F43F5E"]
    for idx, cname in enumerate(all_classes):
        counts = [class_counts[client][idx] if idx < len(class_counts[client]) else 0 for client in client_names]
        if sum(counts) > 0:
            fig.add_trace(go.Bar(
                x=client_names,
                y=counts,
                name=cname,
                marker_color=colors[idx % len(colors)]
            ))

    fig.update_layout(barmode="stack")
    return apply_clean_layout(fig, "Traffic Class Distribution Across Organizations", "Organization / Client", "Sample Count")

def plot_privacy_tradeoff(
    sigmas: List[float],
    accuracies: List[float],
    f1_scores: List[float]
) -> go.Figure:
    """Utility vs Differential Privacy Noise (sigma) trade-off curve."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[str(s) for s in sigmas], y=accuracies,
        mode="lines+markers",
        name="Accuracy",
        line=dict(color=COLOR_PRIMARY, width=2.5),
        marker=dict(size=7)
    ))

    fig.add_trace(go.Scatter(
        x=[str(s) for s in sigmas], y=f1_scores,
        mode="lines+markers",
        name="Macro F1-Score",
        line=dict(color=COLOR_SECONDARY, width=2.5, dash="dash"),
        marker=dict(size=7)
    ))

    fig.update_layout(yaxis=dict(range=[0.0, 1.05]), hovermode="x unified")
    return apply_clean_layout(fig, "Utility vs. Differential Privacy Noise (σ)", "DP Noise Scale (σ)", "Performance Score")
