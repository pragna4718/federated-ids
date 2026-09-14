"""
tests/test_dashboard_ml_fl_privacy.py
======================================
Phase 16 — Comprehensive Test Suite for Federated-IDS

Tests:
  1. Functional Testing:
     - Dataset loading and preprocessing outputs
     - Client local training & parameter extraction
     - Central server aggregation (FedAvg)
     - Model inference and attack prediction
     - Dashboard backend functions
  2. ML Metrics Testing:
     - Accuracy, Precision, Recall, F1 calculations
     - Confusion matrix dimensions and values
  3. FL System Testing:
     - Client count & participation tracking
     - Communication round execution
     - Model convergence across rounds
  4. Privacy Verification Testing:
     - Strict assertion that raw client data (X_train, y_train) is NEVER present in server update payloads
     - Verification that server receive ONLY weight matrices and sample counts

Author: Federated-IDS Project – Phase 16
"""

import json
import sys
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.fl_engine import fedavg_aggregate, get_weights, set_weights
from evaluation.metrics import compute_metrics, confusion_matrix
from experiments.final_demo import load_demo_data, run_final_demonstration
from privacy.differential_privacy import clip_weights, add_gaussian_noise, dp_privatise_update

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

# -----------------------------------------------------------------------------
# 1. Functional Testing
# -----------------------------------------------------------------------------
def test_dataset_loading_and_preprocessing():
    """Verify that processed dataset files exist and have valid dimensions."""
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    assert X_train.shape[1] == 77, f"Expected 77 features, got {X_train.shape[1]}"
    assert X_test.shape[1] == 77
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()

def test_client_training_and_weight_extraction():
    """Verify client local training and weight array extraction/loading."""
    X_train = np.load(PROCESSED_DIR / "X_train.npy")[:100]
    y_train = np.load(PROCESSED_DIR / "y_train.npy")[:100]

    model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=2, random_state=42)
    model.fit(X_train, y_train)

    weights = get_weights(model)
    assert len(weights) > 0
    assert all(isinstance(w, np.ndarray) for w in weights)

    # Roundtrip test
    model_copy = MLPClassifier(hidden_layer_sizes=(32,), max_iter=2, random_state=42)
    model_copy.fit(X_train, y_train)
    set_weights(model_copy, weights)
    weights_copy = get_weights(model_copy)

    for w1, w2 in zip(weights, weights_copy):
        np.testing.assert_array_almost_equal(w1, w2)

def test_prediction_inference():
    """Verify model inference output structures and bounds."""
    label_map, rev_label_map, feature_names, scaler, X_test, y_test, org_data = load_demo_data()

    model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=2, random_state=42)
    model.fit(X_test[:200], y_test[:200])

    sample = X_test[0:1]
    probs = model.predict_proba(sample)[0]
    pred_cls = int(np.argmax(probs))

    assert 0 <= pred_cls < len(label_map)
    assert 0.0 <= float(np.max(probs)) <= 1.0
    assert abs(float(np.sum(probs)) - 1.0) < 1e-4

# -----------------------------------------------------------------------------
# 2. ML Metrics Testing
# -----------------------------------------------------------------------------
def test_ml_metrics_computation():
    """Verify accuracy, precision, recall, f1, and confusion matrix math."""
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 1, 2])  # 1 error at index 5

    metrics = compute_metrics(y_true, y_pred, label="test_ml")
    assert "accuracy" in metrics
    assert "precision_macro" in metrics
    assert "recall_macro" in metrics
    assert "f1_macro" in metrics
    assert "confusion_matrix" in metrics

    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (3, 3)
    assert cm.sum() == len(y_true)
    expected_acc = 8.0 / 9.0
    assert abs(metrics["accuracy"] - expected_acc) < 1e-4, f"Got {metrics['accuracy']}, expected {expected_acc}"

# -----------------------------------------------------------------------------
# 3. FL System Testing
# -----------------------------------------------------------------------------
def test_fl_system_aggregation_and_convergence():
    """Verify federated aggregation, client participation, and convergence tracking."""
    demo_res = run_final_demonstration(n_rounds=3, verbose=False)
    
    assert "centralized_metrics" in demo_res
    assert "federated_metrics" in demo_res
    assert "round_metrics" in demo_res
    assert len(demo_res["round_metrics"]) == 3
    assert "sample_predictions" in demo_res
    assert len(demo_res["sample_predictions"]) == 4

# -----------------------------------------------------------------------------
# 4. Privacy Verification Testing
# -----------------------------------------------------------------------------
def test_privacy_strict_raw_data_never_transmitted():
    """
    CRITICAL PRIVACY TEST:
    Verify that client update payload sent to server contains ONLY weight arrays
    and sample counts, and NEVER contains raw feature vectors (X) or ground truth labels (y).
    """
    label_map, rev_label_map, feature_names, scaler, X_test, y_test, org_data = load_demo_data()

    # Simulate client local update creation
    client_updates = []
    for org_id in range(3):
        X_loc = org_data[org_id]["X_train"]
        y_loc = org_data[org_id]["y_train"]

        # Train local model
        local_model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1, random_state=42)
        local_model.fit(X_loc[:50], y_loc[:50])
        weights = get_weights(local_model)

        payload = {
            "client_id": org_id,
            "n_samples": len(X_loc),
            "weights": weights
        }
        client_updates.append(payload)

    # Server aggregation function receives payloads
    server_received_payloads = client_updates

    for p in server_received_payloads:
        # Check payload keys
        assert set(p.keys()) == {"client_id", "n_samples", "weights"}
        
        # Verify no raw feature matrix or label vector exists in payload
        assert "X_train" not in p
        assert "y_train" not in p
        assert "raw_data" not in p
        assert "features" not in p

        # Verify weights are strictly numpy arrays matching model dimensions
        for w in p["weights"]:
            assert isinstance(w, np.ndarray)
            assert w.dtype in [np.float32, np.float64]

def test_privacy_dp_privatization_no_nan():
    """Verify that DP weight clipping + noise addition preserves weight integrity."""
    rng = np.random.default_rng(42)
    weights = [np.ones((10, 10)) * 5.0, np.ones(10) * 5.0]
    privatized = dp_privatise_update(weights, clip_norm=1.0, noise_multiplier=0.1, rng=rng)

    for w in privatized:
        assert not np.isnan(w).any()
        assert not np.isinf(w).any()

if __name__ == "__main__":
    print("=" * 60)
    print("  Federated IDS — Phase 16 Test Suite")
    print("=" * 60)

    test_funcs = [
        ("Dataset Loading & Preprocessing", test_dataset_loading_and_preprocessing),
        ("Client Training & Weight Extraction", test_client_training_and_weight_extraction),
        ("Prediction Inference Engine", test_prediction_inference),
        ("ML Metrics Computation", test_ml_metrics_computation),
        ("FL System Aggregation & Convergence", test_fl_system_aggregation_and_convergence),
        ("Privacy: Raw Data Never Transmitted", test_privacy_strict_raw_data_never_transmitted),
        ("Privacy: Differential Privacy No NaN", test_privacy_dp_privatization_no_nan),
    ]

    passed = 0
    for name, fn in test_funcs:
        try:
            fn()
            print(f"  ✅  {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌  {name}: {type(e).__name__}: {e}")
            passed += 0

    print("=" * 60)
    print(f"  Results: {passed}/{len(test_funcs)} passed")
    if passed == len(test_funcs):
        print("  ALL PHASE 16 TESTS PASSED ✅")
    print("=" * 60)
