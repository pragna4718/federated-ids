# Experiment Guide
## Federated IDS — Complete Command Reference

All commands are run from the project root:
```bash
cd /path/to/federated-ids
```

---

## 1. Prerequisites

```bash
pip install -r requirements.txt
pip install shap>=0.42.0   # Gap 6 (only new dependency)
```

---

## 2. Run Tests (Smoke Validation)

```bash
python tests/test_pipeline.py
```

Expected output: `18/18 passed ✅`

---

## 3. Individual Experiment Commands

### E1 — Centralized Baseline
```bash
python experiments/phase7_centralized.py
```
Result: `results/centralized/random_forest_metrics.json`

### E2/E3 — IID + Non-IID FL Comparison (Phase 11)
```bash
python experiments/phase11_compare.py --n-rounds 10 --local-epochs 5 --n-clients 5 --mu 0.01
```
Result: `results/comparison/`

### E4 — Multi-Dimensional Heterogeneity (Gap 1)
```bash
# Smoke test (3 rounds, fast)
python experiments/gap1_heterogeneity.py --smoke

# Full experiment (10 rounds, 1 seed)
python experiments/gap1_heterogeneity.py --n-rounds 10 --local-epochs 5

# Multiple seeds for statistical validation
python experiments/gap1_heterogeneity.py --n-rounds 10 --seeds 42 123
```
Result: `results/gap1_heterogeneity/`

### E6–E8 — Privacy + Security (Gap 2)
```bash
# Smoke test
python experiments/gap2_privacy_security.py --smoke

# Full experiment
python experiments/gap2_privacy_security.py \
  --n-rounds 10 \
  --dp-sigma-sweep 0.0 0.01 0.1 0.5 \
  --malicious-frac 0.2 \
  --scale-factor 10.0
```
Result: `results/gap2_privacy_security/`

### E9–E10 — Zero-Day Detection (Gap 4)
```bash
# Smoke test
python experiments/gap4_zero_day.py --smoke

# Holdout PortScan only
python experiments/gap4_zero_day.py --n-rounds 10 --holdout-classes 10

# Holdout PortScan + DoS Hulk
python experiments/gap4_zero_day.py --n-rounds 10 --holdout-classes 10 4
```
Result: `results/gap4_zero_day/`

### E11–E12 — Concept Drift (Gap 5)
```bash
# Smoke test
python experiments/gap5_concept_drift.py --smoke

# Full experiment (12 rounds, 3 periods)
python experiments/gap5_concept_drift.py --n-rounds 12 --local-epochs 5
```
Result: `results/gap5_concept_drift/`

### E13–E14 — Explainability (Gap 6)
```bash
# Smoke test (fast, 2 rounds, 100 explain samples)
python experiments/gap6_explainability.py --smoke

# Full experiment
python experiments/gap6_explainability.py \
  --n-rounds 5 \
  --n-explain 300 \
  --dp-sigmas 0.0 0.01 0.1 0.5 \
  --top-k 10
```
Result: `results/gap6_explainability/`

---

## 4. Full Experiment Suite (E1–E15)

```bash
# List all experiments and status
python experiments/experiment_runner.py --list

# Smoke test of full matrix
python experiments/experiment_runner.py --all --smoke

# Specific experiments
python experiments/experiment_runner.py --experiments E4 E9 E11

# Full run (all gaps, 10 rounds each)
python experiments/experiment_runner.py --all --n-rounds 10
```

---

## 5. Privacy Demonstration (Phase 13)
```bash
# Basic (data flow + gradient leakage)
python experiments/phase13_privacy.py

# Include DP sweep
python experiments/phase13_privacy.py --run-dp --n-rounds 5
```

---

## 6. Client Generation

```bash
# Non-IID clients (existing, Phase 6)
python experiments/phase6_create_noniid.py

# Multi-dimensional clients (Gap 1)
python -c "
import numpy as np, sys, json
from pathlib import Path
ROOT = Path('.')
sys.path.insert(0, str(ROOT))
from clients.heterogeneous import create_multidim_clients
X = np.load('dataset/processed/X_train.npy')
y = np.load('dataset/processed/y_train.npy')
create_multidim_clients(X, y, Path('dataset/processed/federated/multi_noniid'))
"
```

---

## 7. Temporal / Drift Split
```bash
python -c "
import numpy as np, sys
from pathlib import Path
ROOT = Path('.')
sys.path.insert(0, str(ROOT))
from drift.temporal_split import create_temporal_split
X = np.load('dataset/processed/X_train.npy')
y = np.load('dataset/processed/y_train.npy')
create_temporal_split(X, y, Path('dataset/processed/federated/temporal'))
"
```

---

## 8. Result Files Reference

| Experiment | Key JSON | Key PNG |
|------------|----------|---------|
| E1 | `results/centralized/random_forest_metrics.json` | `random_forest_confusion_matrix.png` |
| E3 | `results/federated/research_noniid/fl_final_metrics.json` | `fl_confusion_matrix.png` |
| E4 | `results/gap1_heterogeneity/heterogeneity_comparison.json` | `heterogeneity_comparison.png` |
| E6–E8 | `results/gap2_privacy_security/privacy_security_comparison.json` | `privacy_security_comparison.png` |
| E9–E10 | `results/gap4_zero_day/zero_day_summary.json` | *(see per-experiment dirs)* |
| E11–E12 | `results/gap5_concept_drift/drift_summary.json` | `drift_round_curves.png` |
| E13–E14 | `results/gap6_explainability/explainability_summary.json` | `stability_vs_privacy.png` |
| Phase 13 | `results/privacy/data_flow_comparison.json` | — |

---

## 9. Configuration

Edit `configs/base.yaml` to change global defaults:

```yaml
federated:
  rounds: 10
  local_epochs: 5

privacy:
  noise_multiplier: 0.1

security:
  malicious_fraction: 0.2
  scale_factor: 10.0
```

---

## 10. Expected Total Runtime

| Mode | Duration |
|------|----------|
| Tests only | ~2 minutes |
| Smoke tests all gaps | ~20 minutes |
| Full E4 (5 configs) | ~2.5 hours |
| Full E6–E8 | ~1 hour |
| Full E9–E10 | ~40 minutes |
| Full E11–E12 | ~50 minutes |
| Full E13–E14 | ~30 minutes |
| **All E1–E15** | **~6 hours** |
