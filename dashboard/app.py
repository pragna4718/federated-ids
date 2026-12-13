"""
dashboard/app.py
================
IEEE Research Analytics Dashboard for Federated-IDS:
"Stress-Testing Federated Intrusion Detection: How Data Heterogeneity,
 Privacy Noise, Malicious Clients, Zero-Day Attacks, and Drift Interact."

All metrics, confusion matrices, convergence curves, aggregation benchmarks,
privacy-fairness-robustness trade-offs, zero-day LOAO evaluations, concept drift
timelines, XAI attributions, and cost measurements are loaded from actual
experimental outputs (`results/`) and live in-session simulations — with
explicit data-provenance badges separating Experimental Results, Live
Simulations, and Illustrative Architecture diagrams.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.results_loader import (
    load_all_experimental_results,
    load_noniid_client_distribution,
)
from dashboard.visualizations import (
    plot_accuracy_vs_rounds,
    plot_aggregation_comparison_bar,
    plot_aggregation_heatmap,
    plot_attack_detection_bar,
    plot_attack_donut_chart,
    plot_centralized_vs_fl,
    plot_client_performance_bar,
    plot_concept_drift_real,
    plot_confusion_matrix_heatmap,
    plot_cost_comparison,
    plot_explainability_bar,
    plot_explanation_stability,
    plot_f1_vs_rounds,
    plot_heterogeneity_fairness_bar,
    plot_malicious_sweep_line,
    plot_noniid_heatmap,
    plot_privacy_multi_config,
    plot_privacy_tradeoff,
    plot_zero_day_comparison,
    plot_zero_day_donut,
)
from experiments.final_demo import load_demo_data, run_final_demonstration

# -----------------------------------------------------------------------------
# Page Config & Unified IEEE Theme CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Federated-IDS | IEEE Research Analytics Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 0 18px 0;
    }
    .sidebar-brand-title {
        color: #ffffff !important;
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .sidebar-brand-sub {
        color: #94a3b8 !important;
        font-size: 0.78rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: transparent !important;
        color: #cbd5e1 !important;
        border-radius: 8px;
        padding: 7px 12px !important;
        margin-bottom: 3px !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: #1e293b !important;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {
        background-color: #1d4ed8 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {
        color: inherit !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label input[type="radio"] {
        display: none !important;
    }
    .sidebar-footer {
        color: #94a3b8;
        font-size: 0.75rem;
        text-align: center;
        margin-top: 24px;
        padding-top: 12px;
        border-top: 1px solid #1e293b;
    }
    .header-left-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
    }
    .header-left-sub {
        font-size: 0.96rem;
        font-weight: 600;
        color: #1d4ed8;
        margin: 2px 0 0 0;
    }
    .header-left-tagline {
        font-size: 0.8rem;
        color: #475569;
        margin: 2px 0 0 0;
    }
    .top-badge-box {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.8rem;
        color: #475569;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 15px 18px;
        display: flex;
        align-items: center;
        gap: 14px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        margin-bottom: 16px;
    }
    .kpi-icon-box {
        width: 46px;
        height: 46px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
    }
    .kpi-title {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        margin: 0;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #0f172a;
        margin: 2px 0;
    }
    .kpi-sub {
        font-size: 0.74rem;
        font-weight: 500;
        margin: 0;
    }
    .dash-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .prov-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 8px;
    }
    .prov-exp { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .prov-sim { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .prov-ill { background: #f3e8ff; color: #6b21a8; border: 1px solid #d8b4fe; }
    .arch-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 10px;
        padding: 8px 0;
    }
    .arch-server-box {
        background: #eff6ff;
        border: 1.5px solid #1d4ed8;
        border-radius: 10px;
        padding: 10px 18px;
        text-align: center;
        width: 78%;
    }
    .arch-arrow-row {
        display: flex;
        justify-content: space-around;
        width: 82%;
        color: #059669;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .arch-privacy-banner {
        background: #f5f3ff;
        border: 1.5px dashed #7c3aed;
        border-radius: 8px;
        padding: 8px;
        text-align: center;
        width: 95%;
        color: #5b21b6;
        font-weight: 700;
        font-size: 0.82rem;
    }
    .arch-clients-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        width: 100%;
    }
    .arch-client-card {
        border-radius: 8px;
        padding: 9px 6px;
        text-align: center;
        font-size: 0.77rem;
    }
    .arch-client-a { background: #eff6ff; border: 1px solid #93c5fd; color: #1e40af; }
    .arch-client-b { background: #ecfdf5; border: 1px solid #6ee7b7; color: #065f46; }
    .arch-client-c { background: #f5f3ff; border: 1px solid #c4b5fd; color: #5b21b6; }
    .arch-boundary-banner {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        border-radius: 8px;
        padding: 7px;
        text-align: center;
        width: 100%;
        color: #991b1b;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .badge-attack {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
    }
    .badge-normal {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


def provenance_badge(kind: str, text: str) -> None:
    cls = {"exp": "prov-exp", "sim": "prov-sim", "ill": "prov-ill"}.get(kind, "prov-exp")
    st.markdown(f'<span class="prov-badge {cls}">{text}</span>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data & Results Loading
# -----------------------------------------------------------------------------
@st.cache_data
def get_dashboard_data():
    return load_demo_data()


@st.cache_data(ttl=15)
def get_experimental_results():
    return load_all_experimental_results()


@st.cache_data
def get_client_distribution():
    return load_noniid_client_distribution("research_noniid", n_clients=5)


try:
    label_map, rev_label_map, feature_names, scaler, X_test, y_test, org_data = get_dashboard_data()
except Exception as e:
    st.error(f"Error loading dataset artifacts: {e}. Run preprocessing/generate_synthetic.py first.")
    st.stop()

exp_results = get_experimental_results()
client_dist = get_client_distribution()

# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <span style="font-size: 1.75rem;">🛡️</span>
        <div>
            <div class="sidebar-brand-title">Federated-IDS</div>
            <div class="sidebar-brand-sub">IEEE Research Analytics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    nav_selection = st.radio(
        "Navigation Menu",
        [
            "🏠 Dashboard Overview",
            "🏗️ System Architecture",
            "⚡ Federated Learning",
            "👥 Client Analysis",
            "📊 Model Performance",
            "⚠️ Attack Detection",
            "🔀 Heterogeneity Analysis",
            "🔒 Privacy & Security",
            "⏳ Concept Drift",
            "🎯 Zero-Day Detection",
            "💡 Explainability (XAI)",
            "📈 Evaluation & Metrics",
            "🔍 Live Flow Inference Engine",
            "ℹ️ About System",
        ],
        index=0,
        label_visibility="collapsed",
    )

    if st.button("🔄 Refresh Experimental Results", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("""
    <div class="sidebar-footer">
        <strong>Experimental Integrity Mode</strong><br/>
        All figures labeled by data provenance
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Top Header & Real KPI Cards
# -----------------------------------------------------------------------------
col_h_left, col_h_right = st.columns([7, 5])
with col_h_left:
    st.markdown("""
    <div>
        <h1 class="header-left-title">Federated-IDS</h1>
        <div class="header-left-sub">Stress-Testing Federated Intrusion Detection</div>
        <div class="header-left-tagline">Data Heterogeneity • Privacy Noise • Poisoning Defense • Zero-Day • Concept Drift</div>
    </div>
    """, unsafe_allow_html=True)

with col_h_right:
    now_str = datetime.now().strftime("%b %d, %Y | %H:%M")
    st.markdown(f"""
    <div style="text-align: right; margin-top: 6px;">
        <div class="top-badge-box">
            <span>📅 {now_str}</span>
            <span style="color: #059669; font-weight: 700;">● Verified Dataset ({len(X_test):,} Test Flows)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Compute real KPIs from results/
fl_noniid = exp_results.get("fl_noniid_final")
fl_iid = exp_results.get("fl_iid_final")
fl_fedprox = exp_results.get("fl_fedprox_final")
n_clients_real = len(client_dist.get("clients", [])) or 5
n_classes_real = len(label_map)
n_attacks_test = int((y_test > 0).sum())

best_acc_str = f"{fl_noniid['accuracy'] * 100:.2f}%" if fl_noniid else "Pending"
best_f1_str = f"Macro F1: {fl_noniid['f1_macro'] * 100:.2f}%" if fl_noniid else "Run run_fl_sklearn.py"
rounds_str = f"{fl_noniid.get('n_rounds', len(exp_results.get('fl_noniid_rounds') or []))}" if fl_noniid else "0"
rounds_sub = "FedAvg Non-IID Rounds" if fl_noniid else "No saved rounds yet"

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
with kpi_col1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box" style="background: #eff6ff; color: #1d4ed8;">👥</div>
        <div>
            <div class="kpi-title">Federated Clients</div>
            <div class="kpi-value">{n_clients_real}</div>
            <div class="kpi-sub" style="color: #1d4ed8;">CICIDS-2017 Non-IID Split</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with kpi_col2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box" style="background: #ecfdf5; color: #059669;">📈</div>
        <div>
            <div class="kpi-title">Non-IID Global Accuracy</div>
            <div class="kpi-value">{best_acc_str}</div>
            <div class="kpi-sub" style="color: #059669;">{best_f1_str}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with kpi_col3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box" style="background: #fef2f2; color: #dc2626;">⚠️</div>
        <div>
            <div class="kpi-title">Test Attack Flows</div>
            <div class="kpi-value">{n_attacks_test:,}</div>
            <div class="kpi-sub" style="color: #dc2626;">{n_classes_real} classes ({len(X_test):,} total test)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with kpi_col4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box" style="background: #f5f3ff; color: #7c3aed;">🔄</div>
        <div>
            <div class="kpi-title">Completed FL Rounds</div>
            <div class="kpi-value">{rounds_str}</div>
            <div class="kpi-sub" style="color: #7c3aed;">{rounds_sub}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Helper for reusable architecture block
# -----------------------------------------------------------------------------
def render_architecture_card():
    provenance_badge("ill", "ILLUSTRATIVE SYSTEM ARCHITECTURE")
    st.markdown("""
    <div class="dash-card">
        <div class="arch-container">
            <div class="arch-server-box">
                <strong>🖥️ Central Aggregation Server</strong><br/>
                <span style="font-size: 0.78rem; color: #1e3a8a;">FedAvg / FedProx / Coord-Median / Trimmed Mean | Global IDS Model</span>
            </div>
            <div class="arch-arrow-row">
                <span>⬆️ Local Weight Updates W_k</span>
                <span>⬇️ Broadcast Global Model W^(t+1)</span>
            </div>
            <div class="arch-privacy-banner">
                🔒 Parameter-Only Channel (Update L2 Clip C=1.0 + Optional Gaussian Noise σ)
            </div>
            <div class="arch-clients-grid">
                <div class="arch-client-card arch-client-a">
                    <strong>🏢 Org 1: ISP / Cloud</strong><br/>DoS-Heavy Local Data
                </div>
                <div class="arch-client-card arch-client-b">
                    <strong>🏢 Org 2: Enterprise IT</strong><br/>BruteForce / Bot Data
                </div>
                <div class="arch-client-card arch-client-c">
                    <strong>🏢 Org 3: Web-Facing</strong><br/>Web / PortScan Data
                </div>
            </div>
            <div class="arch-boundary-banner">
                🚫 Raw Network Flows (77 Features) Never Leave Client Premises
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Page Views
# -----------------------------------------------------------------------------
if nav_selection == "🏠 Dashboard Overview":
    row1_col1, row1_col2 = st.columns([5.5, 6.5])
    with row1_col1:
        render_architecture_card()
    with row1_col2:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS")
        iid_r = exp_results.get("fl_iid_rounds") or []
        noniid_r = exp_results.get("fl_noniid_rounds") or []
        fedprox_r = exp_results.get("fl_fedprox_rounds") or []
        cent = exp_results.get("centralized_rf")
        if noniid_r or iid_r:
            ref = noniid_r or iid_r
            fig_perf = plot_accuracy_vs_rounds(
                [r["round"] for r in ref],
                [r["accuracy"] for r in noniid_r] if noniid_r else [r["accuracy"] for r in iid_r],
                series_b=[r["accuracy"] for r in fedprox_r] if fedprox_r else None,
                centralized_baseline=cent["accuracy"] if cent else None,
                series_iid=[r["accuracy"] for r in iid_r] if iid_r else None,
                title="Global Test Accuracy Across FL Rounds (Actual Experiments)",
            )
            st.plotly_chart(fig_perf, width="stretch")
        else:
            st.info("Run `experiments/run_fl_sklearn.py` and `experiments/phase11_compare.py` to display convergence curves.")

    row2_col1, row2_col2 = st.columns([6, 6])
    with row2_col1:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 1")
        gap1_c = (exp_results.get("gap1_clients") or {}).get("Label_NonIID")
        if gap1_c and gap1_c.get("per_client"):
            pc = gap1_c["per_client"]
            st.plotly_chart(
                plot_client_performance_bar(
                    [c["client_name"] for c in pc],
                    [c["accuracy"] for c in pc],
                    [c["precision_macro"] for c in pc],
                    [c["recall_macro"] for c in pc],
                    [c["f1_macro"] for c in pc],
                    title="Per-Client Performance (Label Non-IID Split)",
                ),
                width="stretch",
            )
        else:
            st.info("Run `experiments/gap1_heterogeneity.py` to populate client performance.")

    with row2_col2:
        provenance_badge("exp", "ACTUAL TEST DATASET DISTRIBUTION")
        u_cls, u_cnt = np.unique(y_test, return_counts=True)
        st.plotly_chart(
            plot_attack_donut_chart(
                [rev_label_map[int(k)] for k in u_cls],
                [int(v) for v in u_cnt],
                total_samples=len(y_test),
                title="CICIDS-2017 Test Split Class Distribution",
            ),
            width="stretch",
        )

    row3_col1, row3_col2 = st.columns([6.5, 5.5])
    with row3_col1:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 5")
        g5 = exp_results.get("gap5_runs") or {}
        e11 = (g5.get("E11_FedAvg_drift") or {}).get("rounds") or []
        e12 = (g5.get("E12_FedProx_drift") or {}).get("rounds") or []
        if e11 or e12:
            st.plotly_chart(plot_concept_drift_real(e11, e12), width="stretch")
        else:
            st.info("Run `experiments/gap5_concept_drift.py` to populate concept drift timeline.")

    with row3_col2:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 2 BENCHMARK")
        bench = exp_results.get("gap2_benchmark") or {}
        mat_rows = bench.get("aggregation_vs_attack") or []
        if mat_rows:
            st.plotly_chart(plot_aggregation_heatmap(mat_rows), width="stretch")
        else:
            st.info("Run `experiments/gap2_aggregation_benchmark.py` to display Byzantine aggregation resilience.")

    row4_col1, row4_col2 = st.columns([5.5, 6.5])
    with row4_col1:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 4")
        g4_reps = exp_results.get("gap4_reports") or {}
        if g4_reps:
            first_key = sorted(g4_reps.keys())[0]
            zd = g4_reps[first_key]["zero_day"]
            st.plotly_chart(
                plot_zero_day_donut(zd["zeroday_recall"] * 100.0, zd.get("unseen_class_name", "Zero-Day")),
                width="stretch",
            )
        else:
            st.info("Run `experiments/gap4_zero_day.py` for zero-day detection results.")

    with row4_col2:
        provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 6")
        fl_imp = exp_results.get("gap6_fl_imp")
        if fl_imp and fl_imp.get("ranked"):
            top10 = fl_imp["ranked"][:10]
            st.plotly_chart(
                plot_explainability_bar(
                    [r["feature"] for r in top10],
                    [r.get("importance_mean", 0.0) for r in top10],
                    title="Federated MLP Top-10 Features (Permutation Importance)",
                    xaxis_title="Importance (Δ Macro F1)",
                ),
                width="stretch",
            )
        else:
            st.info("Run `experiments/gap6_explainability.py` for feature attributions.")

elif nav_selection == "🏗️ System Architecture":
    st.markdown("### System Architecture & Data Isolation Boundary")
    render_architecture_card()
    fig_path = PROJECT_ROOT / "results" / "figures" / "architecture" / "federated_architecture.png"
    if fig_path.exists():
        st.markdown("#### Exported IEEE Paper Architecture Figure")
        st.image(str(fig_path), width="stretch")

elif nav_selection in ("⚡ Federated Learning", "📊 Model Performance"):
    st.markdown("### Federated Learning & Global Model Performance")
    provenance_badge("exp", "SAVED EXPERIMENTS + LIVE IN-SESSION SIMULATION")

    col_s1, col_s2 = st.columns([4, 8])
    with col_s1:
        n_sim_rounds = st.slider("Live Demo Rounds", min_value=1, max_value=15, value=5)
        st.caption("Runs `experiments.final_demo.run_final_demonstration` on the 3-Org Non-IID split and plots the actual measured per-round metrics.")
        btn_sim = st.button("▶ Run Live 3-Org Simulation", type="primary", width="stretch")
        if btn_sim:
            with st.spinner("Training 3-Org Federated MLP..."):
                st.session_state["sim_results"] = run_final_demonstration(n_rounds=n_sim_rounds, verbose=False)

    with col_s2:
        if "sim_results" in st.session_state:
            provenance_badge("sim", "LIVE IN-SESSION SIMULATION RESULT")
            demo_res = st.session_state["sim_results"]
            r_df = pd.DataFrame(demo_res["round_metrics"])
            r_list = r_df["round"].tolist()
            cent_m = demo_res["centralized_metrics"]
            fl_m = demo_res["federated_metrics"]
            st.plotly_chart(
                plot_accuracy_vs_rounds(
                    r_list,
                    r_df["accuracy"].tolist(),
                    centralized_baseline=cent_m["accuracy"],
                    label_a="3-Org Federated MLP (Live)",
                    title="Live 3-Org Simulation: Actual Test Accuracy per Round",
                ),
                width="stretch",
            )
            if "f1_macro" in r_df.columns:
                st.plotly_chart(
                    plot_f1_vs_rounds(
                        r_list,
                        r_df["f1_macro"].tolist(),
                        centralized_baseline=cent_m["f1_macro"],
                        label_a="3-Org Federated MLP (Live)",
                        title="Live 3-Org Simulation: Actual Macro F1 per Round",
                    ),
                    width="stretch",
                )
            else:
                comp_df = pd.DataFrame([
                    {
                        "Model": "Centralized RF (3-Org Union)",
                        "Accuracy": f"{cent_m['accuracy']*100:.2f}%",
                        "Macro F1": f"{cent_m['f1_macro']*100:.2f}%",
                        "Precision (M)": f"{cent_m['precision_macro']*100:.2f}%",
                        "Recall (M)": f"{cent_m['recall_macro']*100:.2f}%",
                        "FPR (M)": f"{cent_m['fpr_macro']*100:.2f}%",
                    },
                    {
                        "Model": "3-Org Federated MLP (Final Round)",
                        "Accuracy": f"{fl_m['accuracy']*100:.2f}%",
                        "Macro F1": f"{fl_m['f1_macro']*100:.2f}%",
                        "Precision (M)": f"{fl_m['precision_macro']*100:.2f}%",
                        "Recall (M)": f"{fl_m['recall_macro']*100:.2f}%",
                        "FPR (M)": f"{fl_m['fpr_macro']*100:.2f}%",
                    },
                ])
                st.dataframe(comp_df, width="stretch")
        else:
            iid_r = exp_results.get("fl_iid_rounds") or []
            noniid_r = exp_results.get("fl_noniid_rounds") or []
            fedprox_r = exp_results.get("fl_fedprox_rounds") or []
            cent = exp_results.get("centralized_rf")
            if noniid_r or iid_r:
                ref = noniid_r or iid_r
                st.plotly_chart(
                    plot_accuracy_vs_rounds(
                        [r["round"] for r in ref],
                        [r["accuracy"] for r in noniid_r] if noniid_r else [r["accuracy"] for r in iid_r],
                        series_b=[r["accuracy"] for r in fedprox_r] if fedprox_r else None,
                        centralized_baseline=cent["accuracy"] if cent else None,
                        series_iid=[r["accuracy"] for r in iid_r] if iid_r else None,
                    ),
                    width="stretch",
                )
                st.plotly_chart(
                    plot_f1_vs_rounds(
                        [r["round"] for r in ref],
                        [r["f1_macro"] for r in noniid_r] if noniid_r else [r["f1_macro"] for r in iid_r],
                        series_b=[r["f1_macro"] for r in fedprox_r] if fedprox_r else None,
                        centralized_baseline=cent["f1_macro"] if cent else None,
                        series_iid=[r["f1_macro"] for r in iid_r] if iid_r else None,
                    ),
                    width="stretch",
                )
            else:
                st.info("Click 'Run Live 3-Org Simulation' or run `experiments/phase11_compare.py`.")

elif nav_selection in ("👥 Client Analysis", "🔀 Heterogeneity Analysis"):
    st.markdown("### Client Fairness & Multi-Dimensional Heterogeneity")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — DATASET & GAP 1")

    mat = client_dist.get("matrix")
    if mat is not None and mat.size > 0:
        c_lbls = [f"Client {c['client_id']}: {c['name']} ({c['n_samples']:,})" for c in client_dist["clients"]]
        st.plotly_chart(
            plot_noniid_heatmap(mat, c_lbls, client_dist["class_names"]),
            width="stretch",
        )

    gap1_sum = exp_results.get("gap1_summary")
    gap1_clients = exp_results.get("gap1_clients") or {}
    col1, col2 = st.columns(2)
    with col1:
        if gap1_sum:
            st.plotly_chart(plot_heterogeneity_fairness_bar(gap1_sum), width="stretch")
        else:
            st.info("Run `experiments/gap1_heterogeneity.py` to display heterogeneity summary.")
    with col2:
        exp_choice = st.selectbox("Select Split Setting for Per-Client Breakdown", list(gap1_clients.keys()) or ["None"])
        if exp_choice in gap1_clients:
            cm = gap1_clients[exp_choice]
            pc = cm["per_client"]
            fair = cm.get("fairness", {})
            st.plotly_chart(
                plot_client_performance_bar(
                    [c["client_name"] for c in pc],
                    [c["accuracy"] for c in pc],
                    [c["precision_macro"] for c in pc],
                    [c["recall_macro"] for c in pc],
                    [c["f1_macro"] for c in pc],
                    title=f"Per-Client Metrics ({exp_choice}) | Jain={fair.get('jain_fairness_index', 0):.3f}",
                ),
                width="stretch",
            )

elif nav_selection == "⚠️ Attack Detection":
    st.markdown("### Per-Class Attack Detection & Confusion Matrix")
    provenance_badge("exp", "ACTUAL EVALUATION METRICS (ZERO DUMMY ARRAYS)")

    eval_sources = {}
    if exp_results.get("fl_noniid_final"):
        eval_sources["FL Non-IID (FedAvg)"] = exp_results["fl_noniid_final"]
    if exp_results.get("fl_fedprox_final"):
        eval_sources["FL Non-IID (FedProx)"] = exp_results["fl_fedprox_final"]
    if exp_results.get("fl_iid_final"):
        eval_sources["FL IID (FedAvg)"] = exp_results["fl_iid_final"]
    if exp_results.get("centralized_rf"):
        eval_sources["Centralized Random Forest"] = exp_results["centralized_rf"]

    if eval_sources:
        selected_model = st.selectbox("Select Evaluated Model", list(eval_sources.keys()))
        m_obj = eval_sources[selected_model]
        pc = m_obj.get("per_class", {})
        ordered_indices = sorted(pc.keys(), key=lambda x: int(x))
        cnames = [pc[k]["class_name"] for k in ordered_indices]
        precs = [pc[k]["precision"] for k in ordered_indices]
        recs = [pc[k]["recall"] for k in ordered_indices]
        f1s = [
            (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            for p, r in zip(precs, recs)
        ]
        st.plotly_chart(
            plot_attack_detection_bar(cnames, precs, recs, f1s, title=f"Per-Class Detection — {selected_model}"),
            width="stretch",
        )
        cm = np.array(m_obj.get("confusion_matrix", []))
        if cm.size > 0:
            st.plotly_chart(
                plot_confusion_matrix_heatmap(cm, cnames, title=f"Row-Normalized Confusion Matrix — {selected_model}"),
                width="stretch",
            )
    else:
        st.info("Run `phase7_centralized.py` or `run_fl_sklearn.py` to generate real confusion matrices.")

elif nav_selection == "🔒 Privacy & Security":
    st.markdown("### Byzantine-Robust Aggregation & Differential Privacy Analysis")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 2 BENCHMARK")

    bench = exp_results.get("gap2_benchmark")
    if bench:
        st.info(
            "**Privacy Accounting Notice:** Differential Privacy here applies update-level L2 weight clipping "
            "(`C = 1.0`) + Gaussian noise `N(0, (σC)²)`. Formal `(ε, δ)` privacy-budget accounting (e.g., via Opacus/RDP) "
            "is not computed; `σ` levels are reported directly rather than as formal `ε` guarantees."
        )
        mat_rows = bench.get("aggregation_vs_attack") or []
        sweep_rows = bench.get("malicious_sweep") or []
        dp_rows = bench.get("dp_robustness_fairness") or []

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_aggregation_comparison_bar(mat_rows, metric="f1_macro"), width="stretch")
        with col2:
            st.plotly_chart(plot_aggregation_heatmap(mat_rows), width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            atk_sel = st.selectbox("Poisoning Attack for Malicious Sweep", ["gradient_scaling", "sign_flip"])
            st.plotly_chart(plot_malicious_sweep_line(sweep_rows, attack_context=atk_sel), width="stretch")
        with col4:
            st.plotly_chart(
                plot_privacy_multi_config(
                    dp_rows, metric="f1_macro", ylabel="Macro F1-Score (%)",
                    title="Defense Efficiency Under DP Noise (Macro F1)",
                ),
                width="stretch",
            )

        col5, col6 = st.columns(2)
        with col5:
            st.plotly_chart(
                plot_privacy_multi_config(
                    dp_rows, metric="jain_fairness_index", ylabel="Jain's Fairness Index [0, 1]",
                    title="Privacy Noise vs. Client Fairness (Jain's Index)",
                ),
                width="stretch",
            )
        with col6:
            st.plotly_chart(
                plot_privacy_multi_config(
                    dp_rows, metric="worst_client_f1", ylabel="Worst-Client F1 (%)",
                    title="Privacy Noise vs. Worst-Organization Performance",
                ),
                width="stretch",
            )
    else:
        st.info("Run `experiments/gap2_aggregation_benchmark.py` to view Byzantine aggregation and DP trade-offs.")

elif nav_selection == "⏳ Concept Drift":
    st.markdown("### Concept Drift Analysis Across Temporal Periods")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 5")

    g5 = exp_results.get("gap5_runs") or {}
    e11 = (g5.get("E11_FedAvg_drift") or {}).get("rounds") or []
    e12 = (g5.get("E12_FedProx_drift") or {}).get("rounds") or []
    if e11 or e12:
        st.plotly_chart(plot_concept_drift_real(e11, e12), width="stretch")
        g5_sum = exp_results.get("gap5_summary") or {}
        if g5_sum:
            rows = []
            for name, obj in g5_sum.items():
                da = obj.get("drift_analysis", {})
                rows.append({
                    "Experiment": name,
                    "Final Macro F1": obj.get("final_f1"),
                    "Best Macro F1": obj.get("best_f1"),
                    "P1->P2 Drop": (da.get("drift_P1_to_P2") or {}).get("f1_drop"),
                    "P2->P3 Drop": (da.get("drift_P2_to_P3") or {}).get("f1_drop"),
                    "Runtime (s)": obj.get("total_time_s"),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch")
    else:
        st.info("Run `experiments/gap5_concept_drift.py` to populate concept drift analysis.")

elif nav_selection == "🎯 Zero-Day Detection":
    st.markdown("### Zero-Day / Leave-One-Attack-Out (LOAO) Evaluation")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 4")

    g4_reps = exp_results.get("gap4_reports") or {}
    if g4_reps:
        st.warning(
            "**Scientific Interpretation Note:** The held-out attack class is completely removed from all client "
            "training shards (no trained output neuron exists for it). Zero-day detection measures binary flagging "
            "(predicted as any non-`BENIGN` attack class) rather than exact unseen-class naming."
        )
        st.plotly_chart(plot_zero_day_comparison(g4_reps), width="stretch")
        sel_zd = st.selectbox("Inspect Holdout Run", sorted(g4_reps.keys()))
        zd_obj = g4_reps[sel_zd]["zero_day"]
        col1, col2 = st.columns([5, 7])
        with col1:
            st.plotly_chart(
                plot_zero_day_donut(zd_obj["zeroday_recall"] * 100.0, zd_obj.get("unseen_class_name", "Zero-Day")),
                width="stretch",
            )
        with col2:
            pred_dist = zd_obj.get("predicted_as_distribution", {})
            df_zd = pd.DataFrame([
                {
                    "Predicted Known Index": int(k),
                    "Classification Role": "BENIGN (Missed)" if str(k) == "0" else f"Known Attack Class {k} (Flagged)",
                    "Sample Count": int(v),
                }
                for k, v in sorted(pred_dist.items(), key=lambda kv: kv[1], reverse=True)
            ])
            st.dataframe(df_zd, width="stretch")
    else:
        st.info("Run `experiments/gap4_zero_day.py` to populate Leave-One-Attack-Out zero-day evaluation.")

elif nav_selection == "💡 Explainability (XAI)":
    st.markdown("### Explainable AI (XAI) & Privacy-Explainability Stability")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL RESULTS — GAP 6")

    rf_imp = exp_results.get("gap6_rf_imp")
    fl_imp = exp_results.get("gap6_fl_imp")
    shap_data = exp_results.get("gap6_shap")
    stab = exp_results.get("gap6_summary") or exp_results.get("gap6_stability")
    agree = exp_results.get("gap6_rf_fl_agree")

    if agree:
        st.caption(
            f"Centralized RF vs. Federated MLP Top-10 Agreement: "
            f"**Jaccard = {agree.get('jaccard_topk', 0):.3f}**, "
            f"**Spearman ρ = {agree.get('spearman_rho', 0):.3f}**, "
            f"**Cosine = {agree.get('cosine_similarity', 0):.3f}**"
        )

    col1, col2 = st.columns(2)
    with col1:
        if fl_imp and fl_imp.get("ranked"):
            top10 = fl_imp["ranked"][:10]
            st.plotly_chart(
                plot_explainability_bar(
                    [r["feature"] for r in top10],
                    [r.get("importance_mean", 0.0) for r in top10],
                    title="Federated MLP Top-10 Features (Permutation)",
                    xaxis_title="Permutation Drop (Δ Macro F1)",
                ),
                width="stretch",
            )
    with col2:
        if shap_data and shap_data.get("ranked"):
            top10_s = shap_data["ranked"][:10]
            st.plotly_chart(
                plot_explainability_bar(
                    [r["feature"] for r in top10_s],
                    [r.get("mean_abs_shap", 0.0) for r in top10_s],
                    title=f"SHAP Mean |SHAP| Top-10 (TreeExplainer, n={shap_data.get('n_samples', 0)})",
                    xaxis_title="Mean |SHAP Value|",
                ),
                width="stretch",
            )
        elif rf_imp and rf_imp.get("ranked"):
            top10_r = rf_imp["ranked"][:10]
            st.plotly_chart(
                plot_explainability_bar(
                    [r["feature"] for r in top10_r],
                    [r.get("importance", 0.0) for r in top10_r],
                    title="Centralized RF Top-10 Features (MDI)",
                    xaxis_title="MDI Score",
                ),
                width="stretch",
            )

    if stab:
        st.plotly_chart(plot_explanation_stability(stab), width="stretch")

elif nav_selection == "📈 Evaluation & Metrics":
    st.markdown("### Evaluation Summary, Cost Feasibility & IEEE Figures")
    provenance_badge("exp", "ACTUAL EXPERIMENTAL METRICS & EXPORTED IEEE FIGURES")

    cent = exp_results.get("centralized_rf")
    iid_f = exp_results.get("fl_iid_final")
    noniid_f = exp_results.get("fl_noniid_final")
    fedprox_f = exp_results.get("fl_fedprox_final")

    if cent and iid_f and noniid_f:
        cats = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1 (Macro)"]
        keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        st.plotly_chart(
            plot_centralized_vs_fl(
                cats,
                [cent.get(k, 0.0) for k in keys],
                [iid_f.get(k, 0.0) for k in keys],
                [noniid_f.get(k, 0.0) for k in keys],
                fl_fedprox_scores=[fedprox_f.get(k, 0.0) for k in keys] if fedprox_f else None,
            ),
            width="stretch",
        )

    bench = exp_results.get("gap2_benchmark") or {}
    clean_rows = [r for r in (bench.get("aggregation_vs_attack") or []) if r.get("attack") == "clean"]
    if clean_rows:
        st.caption(
            "**Communication Measurement Note:** Transmitted MB reflects simulated in-memory NumPy weight exchange "
            "(`2 × N_clients × model_bytes` per round, 100% participation). Physical network bandwidth/latency is not simulated."
        )
        st.plotly_chart(plot_cost_comparison(clean_rows), width="stretch")

    fig_root = PROJECT_ROOT / "results" / "figures"
    png_files = sorted(fig_root.rglob("*.png")) if fig_root.exists() else []
    if png_files:
        st.markdown(f"#### Exported IEEE Research Figures (`{len(png_files)}` PNG + PDF/SVG sets)")
        chosen_fig = st.selectbox(
            "Preview Exported 300 DPI Paper Figure",
            [str(p.relative_to(fig_root)) for p in png_files],
        )
        st.image(str(fig_root / chosen_fig), width="stretch")

elif nav_selection == "🔍 Live Flow Inference Engine":
    st.markdown("### Live Network Flow Inference Engine")
    provenance_badge("sim", "LIVE IN-SESSION MODEL INFERENCE ON TEST FLOWS")

    preset = st.selectbox(
        "⚡ Choose Sample Traffic Preset",
        ["Normal BENIGN Flow", "DoS Hulk Attack", "FTP-Patator BruteForce", "PortScan Attack"],
    )
    preset_indices = {"Normal BENIGN Flow": 0, "DoS Hulk Attack": 4, "FTP-Patator BruteForce": 7, "PortScan Attack": 10}
    target_cls = preset_indices[preset]
    match_idx = np.where(y_test == target_cls)[0]
    sample_idx = int(match_idx[0]) if len(match_idx) > 0 else 0
    sample_flow = X_test[sample_idx:sample_idx + 1]

    col_inp1, col_inp2 = st.columns(2)
    with col_inp1:
        st.subheader("Flow Feature Values (First 10 of 77)")
        f_df = pd.DataFrame({"Feature": feature_names[:10], "Normalized Value": sample_flow[0][:10]})
        st.dataframe(f_df, height=320, width="stretch")

    with col_inp2:
        st.subheader("Model Prediction Output")
        if "sim_results" in st.session_state:
            model = st.session_state["sim_results"]["global_model"]
        else:
            with st.spinner("Initializing 3-Org FL Global Model (2 rounds)..."):
                demo_res = run_final_demonstration(n_rounds=2, verbose=False)
                st.session_state["sim_results"] = demo_res
                model = demo_res["global_model"]

        probs = model.predict_proba(sample_flow)[0]
        pred_cls = int(np.argmax(probs))
        pred_name = rev_label_map[pred_cls]
        true_name = rev_label_map[int(y_test[sample_idx])]
        conf = float(np.max(probs)) * 100.0
        is_att = "ATTACK" if pred_cls > 0 else "NORMAL"
        badge_class = "badge-attack" if pred_cls > 0 else "badge-normal"

        st.markdown(f"<h3>Prediction: <span class='{badge_class}'>{is_att}</span></h3>", unsafe_allow_html=True)
        st.markdown(f"**Ground Truth Class:** `{true_name}`")
        st.markdown(f"**Predicted Attack Type:** `{pred_name}`")
        st.markdown(f"**Confidence Score:** `{conf:.2f}%`")
        st.progress(min(conf / 100.0, 1.0))

        top_indices = np.argsort(probs)[::-1][:5]
        top_df = pd.DataFrame({
            "Class": [rev_label_map[int(i)] for i in top_indices],
            "Probability": [f"{probs[i] * 100:.2f}%" for i in top_indices],
        })
        st.table(top_df)

elif nav_selection == "ℹ️ About System":
    st.markdown("### About Federated-IDS Project")
    st.markdown("""
    <div class="dash-card">
        <h3>Stress-Testing Federated Intrusion Detection</h3>
        <p><strong>Title:</strong> Stress-Testing Federated Intrusion Detection: How Data Heterogeneity,
        Privacy Noise, Malicious Clients, Zero-Day Attacks, and Drift Interact.</p>
        <ul>
            <li><strong>Heterogeneity (Gap 1):</strong> Multi-dimensional Non-IID splits (label, feature, quantity, temporal) with FedAvg & FedProx.</li>
            <li><strong>Privacy & Security (Gap 2):</strong> Update-level L2 clipping & Gaussian noise (without formal (ε, δ) budget accounting) evaluated alongside Gradient Scaling, Sign Flip, Coordinate-wise Median, and Trimmed Mean.</li>
            <li><strong>Client Fairness (Gap 3):</strong> Per-client precision/recall/F1, worst-client F1, and Jain's Fairness Index.</li>
            <li><strong>Zero-Day Detection (Gap 4):</strong> Leave-One-Attack-Out (LOAO) binary attack flagging on held-out PortScan and DoS Hulk classes.</li>
            <li><strong>Concept Drift (Gap 5):</strong> Chronological 3-period CICIDS-2017 traffic shifts comparing FedAvg and FedProx adaptation.</li>
            <li><strong>Explainability (Gap 6):</strong> Centralized RF MDI, FL Permutation Importance, TreeExplainer SHAP summary, and DP explanation stability.</li>
            <li><strong>Paper Figure Export:</strong> Synchronized 300 DPI PNG, PDF, and SVG figures under <code>results/figures/</code>.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
