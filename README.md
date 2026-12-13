# Federated-IDS

**Stress-Testing Federated Intrusion Detection: How Data Heterogeneity, Privacy Noise, Malicious Clients, Zero-Day Attacks, and Drift Interact**

Federated-IDS is an end-to-end research framework and interactive analytics platform for privacy-preserving multi-class Network Intrusion Detection (IDS) across decentralized organizations using CICIDS-2017 traffic features (77 features, 15 classes).

---

## 1. Architecture & Model Stack

The repository includes two complementary ML/FL stacks configured via [`configs/base.yaml`](configs/base.yaml):

1. **Scikit-learn FL Engine (Primary Experiment & Dashboard Pipeline — [`experiments/fl_engine.py`](experiments/fl_engine.py))**
   - **Federated Model:** `MLPClassifier` with 3 hidden layers `(256, 128, 64)`, `relu` activation, `adam` optimizer (`learning_rate_init=5e-4`, `batch_size=256`, `warm_start=True`).
   - **Centralized Baseline:** `RandomForestClassifier` (`n_estimators=100`, `class_weight="balanced"`) in [`experiments/phase7_centralized.py`](experiments/phase7_centralized.py) and [`experiments/final_demo.py`](experiments/final_demo.py).
   - **Parameter Exchange:** In-memory NumPy weight extraction/injection (`coefs_`, `intercepts_`) supporting **FedAvg** and **FedProx** (`apply_proximal_correction` with $\mu = 0.01$).

2. **PyTorch + Flower Stack ([`models/ids_net.py`](models/ids_net.py), [`clients/fl_client.py`](clients/fl_client.py), [`server/fl_server.py`](server/fl_server.py), [`experiments/run_fl.py`](experiments/run_fl.py))**
   - **`IDSNet` (`nn.Module`):** `Linear(77, 256) + BatchNorm1d + ReLU + Dropout(0.3) → Linear(256, 128) + BatchNorm1d + ReLU + Dropout(0.2) → Linear(128, 64) + BatchNorm1d + ReLU → Linear(64, 15)`.
   - **Flower Simulation:** `IDSClient` (`flwr.client.NumPyClient`) with class-weighted `CrossEntropyLoss` and `IDSFedAvgStrategy` (`flwr.server.strategy.FedAvg`) running in-process without network sockets.

---

## 2. Research Modules (Gaps 1–7)

| Gap | Focus Area | Key Modules & Scripts |
|-----|-----------|------------------------|
| **Gap 1** | Multi-Dimensional Heterogeneity (IID, Label, Feature, Quantity, Multi-dim Non-IID) | [`clients/heterogeneous.py`](clients/heterogeneous.py), [`experiments/gap1_heterogeneity.py`](experiments/gap1_heterogeneity.py) |
| **Gap 2** | Differential Privacy, Poisoning Attacks (`GradientScalingAttack`, `SignFlipAttack`), & Byzantine-Robust Defenses (`Coordinate-wise Median`, `Trimmed Mean`) | [`privacy/differential_privacy.py`](privacy/differential_privacy.py), [`security/poisoning.py`](security/poisoning.py), [`security/defenses.py`](security/defenses.py), [`experiments/gap2_privacy_security.py`](experiments/gap2_privacy_security.py), [`experiments/gap2_aggregation_benchmark.py`](experiments/gap2_aggregation_benchmark.py) |
| **Gap 3** | Client-Level Fairness & Worst-Client Tracking (Jain's Fairness Index, Performance Gap) | [`evaluation/client_metrics.py`](evaluation/client_metrics.py) |
| **Gap 4** | Leave-One-Attack-Out (LOAO) Zero-Day Detection (`PortScan`, `DoS Hulk`) | [`zero_day/unseen_attack.py`](zero_day/unseen_attack.py), [`zero_day/evaluation.py`](zero_day/evaluation.py), [`experiments/gap4_zero_day.py`](experiments/gap4_zero_day.py) |
| **Gap 5** | Temporal Concept Drift Across CICIDS-2017 Eras (BruteForce → DoS → Web/Scan/DDoS) | [`drift/temporal_split.py`](drift/temporal_split.py), [`drift/concept_drift.py`](drift/concept_drift.py), [`experiments/gap5_concept_drift.py`](experiments/gap5_concept_drift.py) |
| **Gap 6** | Explainable AI (RF MDI, FL Permutation Importance, SHAP TreeExplainer, DP Stability) | [`explainability/feature_importance.py`](explainability/feature_importance.py), [`explainability/explanation_stability.py`](explainability/explanation_stability.py), [`experiments/gap6_explainability.py`](experiments/gap6_explainability.py) |
| **Gap 7** | Reproducible Config, Experiment Matrix Runner, & IEEE Paper Figures | [`configs/base.yaml`](configs/base.yaml), [`experiments/experiment_runner.py`](experiments/experiment_runner.py), [`evaluation/research_figures.py`](evaluation/research_figures.py) |

---

## 3. Verified Local Benchmark Summary

All saved results under `results/` were executed on the preprocessed synthetic CICIDS-2017 split (`8,000` train / `1,500` validation / `1,500` test samples, 77 features, 15 classes):

- **Centralized vs. FL Baselines (`8` rounds, `4` local epochs, `results/comparison/experiment_comparison.json`):**
  - Centralized RF: Accuracy `0.6007`, Macro F1 `0.0546`
  - FL IID (FedAvg): Accuracy `0.6647`, Macro F1 `0.3855` (Best Round 3 F1 `0.4335`)
  - FL Non-IID (FedAvg): Accuracy `0.7207`, Macro F1 `0.5318`
  - FL Non-IID (FedProx, $\mu=0.01$): Accuracy `0.7207`, Macro F1 `0.5293`
- **Byzantine Aggregation Matrix (`5` rounds, `3` local epochs, `20%` malicious when attacked, `results/gap2_aggregation_benchmark/aggregation_benchmark.json`):**
  - Clean (0% malicious): FedAvg F1 `0.4288`, FedProx F1 `0.4288`, Coord-Median F1 `0.5086`, Trimmed Mean F1 `0.5183`
  - Gradient Scaling ($\alpha = 10.0$): FedAvg F1 `0.4910`, FedProx F1 `0.4881`, Coord-Median F1 `0.5348`, Trimmed Mean F1 `0.6485`
  - Sign Flip ($-\Delta W$): FedAvg F1 `0.3685`, FedProx F1 `0.3685`, Coord-Median F1 `0.4828`, Trimmed Mean F1 `0.4956`
- **Differential Privacy Accounting Note:** [`privacy/differential_privacy.py`](privacy/differential_privacy.py) applies update-level L2 weight clipping ($C = 1.0$) followed by Gaussian noise $\mathcal{N}(0, (\sigma C)^2)$. Formal $(\varepsilon, \delta)$-DP budget accounting (e.g., via Opacus/RDP) is **not** computed; results report $\sigma$ directly. Notably, clipping full MLP weight vectors to $C = 1.0$ severely degrades utility even at $\sigma = 0.01$.
- **Communication & Compute Instrumentation:** Transmitted MB (`~24.8 MB` for 5 rounds / `~39.7 MB` for 8 rounds) measures simulated in-memory NumPy weight exchange ($2 \times N_{\text{clients}} \times \text{weight\_bytes}$ per round, `100%` client participation); physical network bandwidth and latency are not modeled.

---

## 4. IEEE Research Figure Export System

Publication-ready figures (300 DPI PNG, vector PDF, and SVG) are exported into `results/figures/` by [`evaluation/research_figures.py`](evaluation/research_figures.py) (and [`evaluation/visualizer.py`](evaluation/visualizer.py)) using the unified palette in [`evaluation/ieee_theme.py`](evaluation/ieee_theme.py):

- `results/figures/architecture/` — `federated_architecture.{png,pdf,svg}` *(Illustrative Architecture)*
- `results/figures/federated_learning/` — `federated_convergence`, `client_performance`, `non_iid_distribution_heatmap`
- `results/figures/aggregation/` — `aggregation_comparison`, `poisoning_attack_comparison`, `aggregation_attack_heatmap`
- `results/figures/differential_privacy/` — `privacy_performance_tradeoff`, `privacy_fairness_tradeoff`, `privacy_robustness_tradeoff`
- `results/figures/zero_day/` — `zero_day_detection`, `zero_day_predicted_as`
- `results/figures/concept_drift/` — `concept_drift_analysis`
- `results/figures/explainability/` — `feature_importance`, `shap_summary`, `explanation_stability`
- `results/figures/fairness/` — `client_fairness`, `heterogeneity_fairness`
- `results/figures/computational_cost/` — `communication_overhead`, `computational_cost`

---

## 5. Interactive Streamlit Dashboard

The Streamlit analytics dashboard ([`dashboard/app.py`](dashboard/app.py), [`dashboard/visualizations.py`](dashboard/visualizations.py), [`dashboard/results_loader.py`](dashboard/results_loader.py)) provides 14 sections synchronized with `results/` and explicitly tags each chart as **Actual Experimental Results**, **Live In-Session Simulation**, or **Illustrative System Architecture**:

- Dashboard Overview, System Architecture, Federated Learning (with Live 3-Org Simulation), Client Analysis, Model Performance, Attack Detection (real per-class metrics + 15×15 confusion matrix), Heterogeneity Analysis, Privacy & Security (Byzantine aggregation & DP-fairness-robustness), Concept Drift, Zero-Day Detection (LOAO), Explainability (XAI & SHAP), Evaluation & Metrics (with IEEE figure preview gallery), Live Flow Inference Engine, and About System.

---

## 6. Quick Start & Commands (PowerShell / Windows)

Run all commands from the project directory `c:\Users\sanja\federated-ids\federated-ids`:

```powershell
cd c:\Users\sanja\federated-ids\federated-ids
```

### Launch the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py --browser.gatherUsageStats false
```
Open `http://localhost:8501` in your browser.

### Run Automated Test Suites
```powershell
.\.venv\Scripts\python.exe tests/test_pipeline.py
.\.venv\Scripts\python.exe tests/test_dashboard_ml_fl_privacy.py
```

### Run End-to-End Demo & Experiments
```powershell
# 3-Organization Demo
.\.venv\Scripts\python.exe experiments/final_demo.py

# Centralized & FL Baselines
.\.venv\Scripts\python.exe experiments/phase7_centralized.py --no-lr --sample-frac 1.0
.\.venv\Scripts\python.exe experiments/run_fl_sklearn.py --data-mode research_noniid --n-rounds 8 --local-epochs 4
.\.venv\Scripts\python.exe experiments/phase11_compare.py --n-rounds 8 --local-epochs 4
.\.venv\Scripts\python.exe experiments/phase12_fedprox.py --n-rounds 8 --local-epochs 4 --mu 0.01

# Gap 1–6 Experiments & Extended Aggregation Benchmark
.\.venv\Scripts\python.exe experiments/gap1_heterogeneity.py --n-rounds 6 --local-epochs 3
.\.venv\Scripts\python.exe experiments/gap2_privacy_security.py --n-rounds 5 --local-epochs 3
.\.venv\Scripts\python.exe experiments/gap2_aggregation_benchmark.py --n-rounds 5 --local-epochs 3
.\.venv\Scripts\python.exe experiments/gap4_zero_day.py --n-rounds 6 --local-epochs 3 --holdout-classes 10 4
.\.venv\Scripts\python.exe experiments/gap5_concept_drift.py --n-rounds 9 --local-epochs 3
.\.venv\Scripts\python.exe experiments/gap6_explainability.py --n-rounds 5 --n-explain 200 --n-perm-repeats 2
```

### Regenerate All IEEE Paper Figures (PNG, PDF, SVG)
```powershell
.\.venv\Scripts\python.exe evaluation/visualizer.py
```

---

## 7. Contributors

- **Pragnashri V** (`pragna4718@gmail.com`) — Core FL pipeline, preprocessing, Gaps 1–5 implementation
- **sanjanabhat846** (`sanjanabhat846@gmail.com`) — Streamlit research dashboard, IEEE figure export system, Byzantine aggregation & DP-fairness-robustness benchmarks, SHAP/XAI integration

