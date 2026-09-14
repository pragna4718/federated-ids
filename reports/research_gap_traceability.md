# Research Gap Implementation Plan
## Federated IDS — Gap-to-Implementation Traceability

This document maps each of the 7 research gaps to the implemented solution,
experiment, metrics, and result file.

---

## Summary Table

| Gap | Limitation Addressed | Implemented Solution | Experiment | Key Metrics | Result File |
|-----|---------------------|----------------------|------------|-------------|-------------|
| **Gap 1** | Label-only Non-IID | Multi-dimensional heterogeneity (label + feature + quantity + temporal) | E4 | Global F1, Worst-client F1, Jain Index, Performance Gap | `results/gap1_heterogeneity/heterogeneity_comparison.json` |
| **Gap 2** | Privacy isolated from security | Integrated DP + Poisoning + Robust Aggregation | E6, E7, E8 | F1, FPR, DP σ→utility tradeoff, attack degradation | `results/gap2_privacy_security/privacy_security_comparison.json` |
| **Gap 3** | Global accuracy hides client problems | Per-client F1/FPR/FNR + Jain's fairness index + worst-client tracking | E4, E8, E15 | Per-client F1, Jain Index, Performance Gap, Worst-client F1 | `results/gap*/client_metrics.json` |
| **Gap 4** | Known attacks only | Leave-One-Attack-Out holdout (PortScan + DoS Hulk) | E9, E10 | Zero-day Recall, ZD Miss Rate, Known F1 | `results/gap4_zero_day/zero_day_summary.json` |
| **Gap 5** | Static environment | Temporal concept drift (3 CICIDS periods) + FedProx adaptation | E11, E12 | F1 before/after drift, F1 drop, Recovery rounds | `results/gap5_concept_drift/drift_summary.json` |
| **Gap 6** | No explainability / privacy tradeoff | Permutation importance + DP noise sweep + Jaccard/Spearman stability | E13, E14 | Jaccard top-K, Spearman ρ, Cosine, Rank displacement | `results/gap6_explainability/explainability_summary.json` |
| **Gap 7** | No standardized evaluation | YAML config + E1–E15 runner + reproducible pipeline | E1–E15 | All metrics, same seeds, same format | `results/experiment_run_summary.json` |

---

## Gap 1 — Multi-Dimensional Heterogeneity

### Existing Limitation
The original project simulated heterogeneity only through different label/attack
distributions across clients. Feature distributions, dataset sizes, and temporal
context were identical across clients.

### Implemented Solution
**File:** [`clients/heterogeneous.py`](../clients/heterogeneous.py)

Five dimensions of heterogeneity implemented:
- **A. Label** — different attack class profiles (ISP=DoS, Enterprise=BruteForce, etc.)
- **B. Feature** — Gaussian shift on selected network feature subsets (σ = 0.3–1.0)
- **C. Quantity** — 10%–60% fractions of available class samples per client
- **D. Temporal** — clients assigned to CICIDS temporal periods
- **E. Capability** — different local_epochs (3, 5, 7) per client profile

**Experiment:** `experiments/gap1_heterogeneity.py` (E4)
Compares: IID → Label NonIID → Feature NonIID → Quantity NonIID → Multi-dim NonIID

**Hypothesis H1:** Multi-dimensional Non-IID data significantly degrades standard FedAvg.
**Hypothesis H5:** Global performance hides poor individual-client performance.

---

## Gap 2 — Privacy + Security + Heterogeneous Learning

### Existing Limitation
Privacy was demonstrated only as a data-flow comparison (Phase 13). No DP
mechanism was applied during actual training. No security threats were simulated.

### Implemented Solution

**Privacy:** [`privacy/differential_privacy.py`](../privacy/differential_privacy.py)
- Update-level Gaussian DP: clip weights to bound sensitivity, then add N(0, σ²C²) noise
- σ sweep: {0.0, 0.01, 0.1, 0.5} — increasing privacy level
- Honest documentation: no formal (ε,δ) budget accounting (limitation documented)

**Security:** [`security/poisoning.py`](../security/poisoning.py), [`security/defenses.py`](../security/defenses.py)
- Gradient scaling attack: amplifies update delta by 10× (insider threat model)
- Coordinate-wise median: Byzantine-robust aggregation (robust to ≤(n-1)/2 malicious)
- Trimmed mean: alternative robust aggregator

**Experiment:** `experiments/gap2_privacy_security.py` (E6, E7, E8)

**Hypotheses H3, H4.**

---

## Gap 3 — Client-Level Evaluation

### Existing Limitation
FL was evaluated only using global accuracy and global F1. A model achieving
high global accuracy while failing specific organisations was indistinguishable
from a truly fair model.

### Implemented Solution

**File:** [`evaluation/client_metrics.py`](../evaluation/client_metrics.py)

For every FL round and final model:
- Per-client: Accuracy, F1-macro, F1-weighted, Precision, Recall, FPR, FNR
- Fairness: mean/min/max/std F1, performance gap (max-min), **Jain's fairness index**
- Worst-client tracking: which organisation suffers most?
- Visualisations: client F1 bar chart, per-client F1 over rounds

Integrated into ALL gap experiments (Gap 1, 2, 4, 5) — not just a separate module.

**Hypothesis H5:** Global performance hides poor individual-client performance.

---

## Gap 4 — Zero-Day Attack Detection

### Existing Limitation
All experiments trained and tested on the same set of known attack classes.
No evaluation of model behaviour on genuinely unseen attack types existed.

### Implemented Solution

**Files:** [`zero_day/unseen_attack.py`](../zero_day/unseen_attack.py), [`zero_day/evaluation.py`](../zero_day/evaluation.py)

Leave-One-Attack-Out (LOAA) protocol:
- **Primary holdout:** PortScan (class 10) — 13,623 test samples
- **Secondary holdout:** DoS Hulk (class 4) — 25,927 test samples
- Unseen class completely removed from ALL client training shards
- Automated leakage check (verified and saved to `zero_day_meta.json`)

Zero-day detection metric:
- Binary recall: fraction of ZD samples not predicted as BENIGN
  (any attack prediction counts as "detected")
- Separately measures: known-attack F1, zero-day recall, zero-day miss rate

**Experiment:** `experiments/gap4_zero_day.py` (E9, E10)

**Hypothesis H6:** Unseen attacks cause significant degradation vs known-attack detection.

---

## Gap 5 — Concept Drift

### Existing Limitation
All experiments used a static random train/test split. The model assumed
a fixed traffic distribution throughout the entire training period.

### Implemented Solution

**Files:** [`drift/temporal_split.py`](../drift/temporal_split.py), [`drift/concept_drift.py`](../drift/concept_drift.py)

Temporal period simulation using CICIDS-2017 day structure:
- **Period 1** (Rounds 1–4): BENIGN + BruteForce (Mon/Tue)
- **Period 2** (Rounds 5–8): BENIGN + DoS (Wednesday)
- **Period 3** (Rounds 9–12): BENIGN + Web/Bot/Scan/DDoS (Thu/Fri)

Client data changes at drift points without model reset — model must adapt.

Measured: F1 before drift, F1 immediately after, F1 after n recovery rounds.

**Experiment:** `experiments/gap5_concept_drift.py` (E11, E12)

**Hypotheses H7, H8.**

---

## Gap 6 — Privacy vs Explainability

### Existing Limitation
No explainability existed. The relationship between DP privacy mechanisms
and the stability/interpretability of model explanations was not studied.

### Implemented Solution

**Files:**
- [`explainability/feature_importance.py`](../explainability/feature_importance.py): RF MDI + permutation importance
- [`explainability/explanation_stability.py`](../explainability/explanation_stability.py): Jaccard, Spearman ρ, cosine, rank displacement

Experiments:
- **E13:** RF (centralized) vs FL (no DP) feature importance comparison
- **E14:** FL feature importance at σ = {0.0, 0.01, 0.1, 0.5} — stability measured

Research question:
> "Does DP noise reduce the interpretability or stability of IDS explanations?"

**Hypothesis H9.**

---

## Gap 7 — Standardized Evaluation Framework

### Existing Limitation
Each phase used different output formats, different evaluation code paths,
and had no unified way to run all experiments reproducibly.

### Implemented Solution

- [`configs/base.yaml`](../configs/base.yaml): Master YAML config (all hyperparameters)
- [`experiments/experiment_runner.py`](../experiments/experiment_runner.py): E1–E15 matrix runner
- [`tests/test_pipeline.py`](../tests/test_pipeline.py): 18 automated tests
- [`reports/EXPERIMENT_GUIDE.md`](EXPERIMENT_GUIDE.md): Complete CLI command reference
- All experiments: same random seeds, same preprocessing, same metric functions

---

## Data Leakage Prevention Checklist

| Check | Status | Verification |
|-------|--------|-------------|
| Test data not in training | ✅ | Preprocessing uses stratified split; test arrays never passed to `fit()` |
| Zero-day class absent from training | ✅ | `create_zero_day_split()` removes class, saves `leakage_check: PASS` in metadata |
| Future temporal samples not in past rounds | ✅ | `temporal_split.py` assigns periods by class, not random |
| Scaler fitted only on training data | ✅ | `preprocess.py` fits `RobustScaler` on X_train only |
| Client test data separate | ✅ | All clients evaluate on global test set, not local train data |
| Bootstrap samples from test set used only for stability | ✅ | `build_bootstrap()` uses X_test for class coverage, not accuracy estimation |

---

## Computational Requirements

| Experiment | Approx. Runtime | Machine |
|------------|----------------|---------|
| E1 (RF baseline) | 8 seconds | Mac M-series |
| E4 (Multi-dim 10 rounds × 5 configs × 1 seed) | ~2.5 hours | Mac M-series |
| E6–E8 (Privacy+Security) | ~1 hour | Mac M-series |
| E9–E10 (Zero-day) | ~40 minutes | Mac M-series |
| E11–E12 (Drift) | ~50 minutes | Mac M-series |
| E13–E14 (Explainability) | ~30 minutes | Mac M-series |
| **Full E1–E15** | **~6 hours** | Mac M-series |

---

## Definition of "Gap Addressed"

A gap is considered **addressed** only when ALL of the following are present:

1. **Implementation** — code written and tested
2. **Experiment** — script that runs the experiment
3. **Metric** — appropriate quantitative measure defined
4. **Result** — result file generated (JSON/PNG/MD)
5. **Comparison** — baseline vs proposed approach compared
6. **Research interpretation** — findings interpreted in context of the hypothesis

This checklist will be completed for each gap once experiments have been executed.
