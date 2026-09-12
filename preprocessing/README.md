# Preprocessing Pipeline — Documentation

## Overview

This directory contains the **Phase 5 data preprocessing pipeline** for the Federated Intrusion Detection System (IDS) project. The pipeline processes the raw **CICIDS-2017** dataset and produces a clean, fully documented set of preprocessed artifacts in `dataset/processed/`.

The pipeline is designed so that **centralized and federated experiments load exactly the same preprocessed data**, ensuring fair and reproducible comparisons.

---

## Files

| File | Purpose |
|------|---------|
| `preprocess.py` | Main pipeline script (entry point) |
| `pipeline_utils.py` | Helper functions called by `preprocess.py` |
| `README.md` | This documentation file |

---

## Preprocessing Steps

### Step 1 — Data Loading & Merging

**Script function:** `pipeline_utils.load_raw_data()`

All 8 CICIDS-2017 CSV files are loaded using `pandas.read_csv()` with:
- `low_memory=False` — prevents incorrect dtype inference on mixed-type columns
- `encoding_errors="replace"` — handles the rare non-UTF-8 bytes present in some CIC files
- `encoding="utf-8"` — explicit encoding

A `source_file` column is appended to each row so that rows can be traced back to their originating day/capture.

All files are concatenated into a single DataFrame.

---

### Step 2 — Column Cleanup

**Script function:** `pipeline_utils.clean_columns()`

**Problem:** The CICIDS-2017 CSV files have:
1. Leading/trailing whitespace in column names (e.g., `" Flow Duration"` instead of `"Flow Duration"`)
2. A duplicate `Fwd Header Length` column (appears at index 34 and 54)

**Fix:**
- Strip whitespace from all column names
- Detect duplicates by tracking seen names; suffix duplicates with `.1`, `.2`, ...
- Drop the `.1` and `.2` duplicate columns

---

### Step 3 — Duplicate Row Removal

**Script function:** `pipeline_utils.remove_duplicates()`

Exact row duplicates are dropped using `DataFrame.drop_duplicates()`. This removes network flow records that were captured identically in multiple files (overlap occurs particularly in the Friday captures).

The number of removed rows is logged and saved to the preprocessing report.

---

### Step 4 — Missing & Infinity Value Handling

**Script function:** `pipeline_utils.handle_missing_and_inf()`

**Problem:** Network flow statistics occasionally produce:
- `Inf` / `-Inf` — division by zero in rate calculations (e.g., `Flow Bytes/s` when `Flow Duration = 0`)
- `NaN` — missing captures or corrupted records

**Fix (in order):**
1. Replace `np.inf` and `-np.inf` with `np.nan`
2. Impute remaining `NaN` with the column **median**

**Why median?** Network traffic features (packet sizes, inter-arrival times, byte counts) are heavily right-skewed. Mean imputation would be severely distorted by outliers; median imputation is far more robust.

The median values used for imputation are saved in `preprocessing_report.json` so the same values can be applied to new data at inference time.

---

### Step 5 — Categorical Encoding

**Script function:** `pipeline_utils.encode_labels()`

Two label representations are produced:

| Column | Description |
|--------|-------------|
| `label_encoded` | Integer-encoded multi-class label (0–N) |
| `label_binary` | Binary: 0 = BENIGN, 1 = ATTACK |

The original `Label` string column is retained in the DataFrame for debugging, but is excluded from the feature matrix.

The mapping from string label to integer is saved as `dataset/processed/label_mapping.json`.

**Class breakdown (CICIDS-2017):**

| Class | Day(s) |
|-------|--------|
| BENIGN | Monday–Friday |
| DDoS | Friday PM |
| PortScan | Friday PM |
| DoS Hulk | Wednesday |
| DoS GoldenEye | Wednesday |
| DoS slowloris | Wednesday |
| DoS Slowhttptest | Wednesday |
| FTP-Patator | Tuesday |
| SSH-Patator | Tuesday |
| Web Attack – Brute Force | Thursday AM |
| Web Attack – XSS | Thursday AM |
| Web Attack – Sql Injection | Thursday AM |
| Infiltration | Thursday PM |
| Bot | Wednesday |
| Heartbleed | Friday AM |

---

### Step 6 — Train / Validation / Test Split

**Script function:** `pipeline_utils.split_data()`

| Split | Fraction | Purpose |
|-------|----------|---------|
| Train | 70% | Model training / federated client data |
| Validation | 15% | Hyperparameter tuning, early stopping |
| Test | 15% | Final evaluation (held-out) |

**Stratification:** `train_test_split(stratify=y)` is used to ensure each split contains the same proportion of each class as the full dataset. This is critical given the severe class imbalance in CICIDS-2017.

---

### Step 7 — Feature Scaling

**Script function:** `pipeline_utils.fit_and_scale()`

**Scaler:** `sklearn.preprocessing.RobustScaler`

**Why RobustScaler?**
- Network traffic features have extreme outliers (e.g., a single large burst flow can have a `Flow Bytes/s` value orders of magnitude above the median)
- `RobustScaler` removes the median and scales by the IQR, making it resistant to outliers
- `StandardScaler` would compress the typical range to near-zero because outliers inflate the standard deviation
- `MinMaxScaler` would compress all "normal" values to a tiny range due to extreme max values

**Critical:** The scaler is fitted **only on the training set** and then applied to validation and test sets. This prevents data leakage.

The fitted scaler is saved as `dataset/processed/scaler.pkl` using `joblib` for use at inference time.

---

### Step 8 — Class Imbalance Handling

**Script function:** `pipeline_utils.compute_weights()`

CICIDS-2017 is severely imbalanced:
- BENIGN: ~80% of records
- Attack classes: some (e.g., Heartbleed, Infiltration, Web Attack – SQL Injection) have fewer than 100 samples

**Strategy: Inverse-frequency class weights**

`sklearn.utils.class_weight.compute_class_weight('balanced', ...)` computes:

```
weight_c = n_samples / (n_classes * n_samples_c)
```

These weights are saved to `dataset/processed/class_weights.json` and should be passed to:
- PyTorch: `nn.CrossEntropyLoss(weight=torch.tensor(weights))`
- scikit-learn estimators: `class_weight={c: w, ...}` parameter

**Optional: SMOTE**

Pass `--use-smote` to apply SMOTE (Synthetic Minority Over-sampling Technique) on the training set. Requires `imbalanced-learn` to be installed.

---

### Step 9 — Federated Client Partitioning

**Script functions:** `partition_iid()`, `partition_non_iid()`

Two partitioning strategies are implemented to simulate different federated learning scenarios:

#### IID (Independent and Identically Distributed)

The training set is randomly shuffled and divided into N equal-sized shards. Each client receives a representative sample of all classes. This simulates a best-case, homogeneous federated setting.

Output: `dataset/processed/federated/iid/client_{0..N-1}/`

#### Non-IID (Heterogeneous)

Each client receives data from a specific capture day. This simulates a realistic scenario where:
- Different organisations observe different traffic patterns
- Monday's client sees only BENIGN traffic
- Wednesday's client sees primarily DoS attacks
- Thursday's client sees primarily web attacks

Output: `dataset/processed/federated/non_iid/client_{0..7}/`

Each client's shard contains a `metadata.json` file documenting the source day, sample count, and class distribution.

---

## Output Files

```
dataset/processed/
├── X_train.npy              float32, shape (N_train, 78)
├── y_train.npy              int32,   shape (N_train,)     – multi-class
├── y_train_binary.npy       int32,   shape (N_train,)     – binary
├── X_val.npy                float32, shape (N_val, 78)
├── y_val.npy                int32,   shape (N_val,)
├── y_val_binary.npy         int32,   shape (N_val,)
├── X_test.npy               float32, shape (N_test, 78)
├── y_test.npy               int32,   shape (N_test,)
├── y_test_binary.npy        int32,   shape (N_test,)
├── scaler.pkl               Fitted RobustScaler (joblib)
├── label_mapping.json       {label_string: int}
├── class_weights.json       {class_int: float_weight}
├── features.json            [ordered list of feature names]
├── pipeline_config.json     Full reproducibility configuration
├── preprocessing_report.json Step-by-step statistics
└── federated/
    ├── iid/
    │   ├── client_0/
    │   │   ├── X_train.npy
    │   │   ├── y_train.npy
    │   │   └── y_train_binary.npy
    │   ├── client_1/ ...
    │   └── client_4/ ...
    └── non_iid/
        ├── client_0/   (Monday — BENIGN only)
        │   ├── X_train.npy
        │   ├── y_train.npy
        │   ├── y_train_binary.npy
        │   └── metadata.json
        ├── client_1/   (Tuesday — FTP/SSH Patator)
        └── ...
```

---

## Running the Pipeline

### Prerequisites

```bash
pip install pandas numpy scikit-learn joblib imbalanced-learn
```

### Basic run

```bash
cd /path/to/federated-ids
python preprocessing/preprocess.py
```

### With SMOTE

```bash
python preprocessing/preprocess.py --use-smote
```

### Custom paths

```bash
python preprocessing/preprocess.py \
    --raw-dir dataset/raw/MachineLearningCVE \
    --out-dir dataset/processed \
    --n-iid-clients 10 \
    --val-size 0.1 \
    --test-size 0.2
```

---

## Loading Processed Data in Experiments

```python
import numpy as np
import joblib
import json

processed_dir = "dataset/processed"

# Load splits
X_train = np.load(f"{processed_dir}/X_train.npy")
y_train = np.load(f"{processed_dir}/y_train.npy")
X_val   = np.load(f"{processed_dir}/X_val.npy")
y_val   = np.load(f"{processed_dir}/y_val.npy")
X_test  = np.load(f"{processed_dir}/X_test.npy")
y_test  = np.load(f"{processed_dir}/y_test.npy")

# Load metadata
with open(f"{processed_dir}/label_mapping.json") as f:
    label_mapping = json.load(f)

with open(f"{processed_dir}/class_weights.json") as f:
    class_weights = json.load(f)

with open(f"{processed_dir}/features.json") as f:
    feature_names = json.load(f)

# Load scaler (for preprocessing new data)
scaler = joblib.load(f"{processed_dir}/scaler.pkl")
```

---

## Reproducibility

All random operations use `random_state=42` by default. The full pipeline configuration is saved to `pipeline_config.json` after each run. To reproduce a run exactly, use the same arguments as recorded in `pipeline_config.json`.
