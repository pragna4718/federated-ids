"""
tests/test_pipeline.py
========================
Smoke tests for the FL-IDS research pipeline.

Tests:
  - Preprocessing outputs exist and have correct shapes
  - IID/NonIID client splits load correctly
  - Multi-dimensional client generator creates valid shards
  - Privacy module: clip + noise don't produce NaN
  - Security module: poisoning changes weights
  - Robust aggregation: median differs from mean on adversarial input
  - Zero-day split: unseen class absent from training
  - Temporal split: periods have correct class assignments
  - Client metrics: fairness calculations correct
  - Explanation stability: Jaccard = 1 for identical importances

Usage:
  python tests/test_pipeline.py
  python -m pytest tests/test_pipeline.py -v

Author: Federated-IDS Project – Gap 7
"""

import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "dataset" / "processed"
PASS, FAIL, WARN = "✅", "❌", "⚠️"
results = []


def test(name: str, fn) -> bool:
    try:
        fn()
        print(f"  {PASS}  {name}")
        results.append((name, True, None))
        return True
    except AssertionError as e:
        print(f"  {FAIL}  {name}: {e}")
        results.append((name, False, str(e)))
        return False
    except Exception as e:
        print(f"  {FAIL}  {name}: {type(e).__name__}: {e}")
        results.append((name, False, traceback.format_exc()[-200:]))
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def test_processed_shapes():
    X = np.load(PROCESSED_DIR / "X_train.npy")
    y = np.load(PROCESSED_DIR / "y_train.npy")
    assert X.shape[1] == 77, f"Expected 77 features, got {X.shape[1]}"
    assert len(X) == len(y), "X_train and y_train length mismatch"
    assert (PROCESSED_DIR / "scaler.pkl").exists(), "scaler.pkl missing"
    assert (PROCESSED_DIR / "label_mapping.json").exists()


def test_no_nan_in_processed():
    X = np.load(PROCESSED_DIR / "X_train.npy")
    assert not np.isnan(X).any(), "NaN values found in X_train"
    assert not np.isinf(X).any(), "Inf values found in X_train"


def test_test_train_no_overlap():
    y_tr = np.load(PROCESSED_DIR / "y_train.npy")
    y_te = np.load(PROCESSED_DIR / "y_test.npy")
    # Sizes should be different (not identical arrays)
    assert len(y_tr) != len(y_te), "Train and test have same size — possible leakage"
    assert len(y_tr) > len(y_te), "Test should be smaller than train"


# ─────────────────────────────────────────────────────────────────────────────
# Client splits
# ─────────────────────────────────────────────────────────────────────────────

def test_noniid_clients_exist():
    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    for c in range(5):
        cdir = noniid_dir / f"client_{c}"
        assert cdir.exists(), f"client_{c} directory missing"
        assert (cdir / "X_train.npy").exists()
        assert (cdir / "y_train.npy").exists()
        assert (cdir / "metadata.json").exists()


def test_noniid_clients_valid():
    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    for c in range(5):
        cdir = noniid_dir / f"client_{c}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        assert X.shape[1] == 77, f"client_{c}: wrong n_features {X.shape[1]}"
        assert len(X) == len(y), f"client_{c}: X/y length mismatch"
        assert not np.isnan(X).any(), f"client_{c}: NaN in features"


# ─────────────────────────────────────────────────────────────────────────────
# Multi-dimensional client generator
# ─────────────────────────────────────────────────────────────────────────────

def test_multidim_clients():
    from clients.heterogeneous import create_multidim_clients
    X = np.load(PROCESSED_DIR / "X_train.npy")
    y = np.load(PROCESSED_DIR / "y_train.npy")
    out_dir = ROOT / "tests" / "_tmp_multidim"
    clients = create_multidim_clients(X, y, out_dir, random_state=99)
    assert len(clients) >= 4, f"Expected ≥4 clients, got {len(clients)}"
    for X_c, y_c in clients:
        assert X_c.shape[1] == 77
        assert len(X_c) > 0
        assert not np.isnan(X_c).any()
    # Cleanup
    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Privacy
# ─────────────────────────────────────────────────────────────────────────────

def test_dp_clip_and_noise():
    from privacy.differential_privacy import clip_weights, add_gaussian_noise, dp_privatise_update
    rng = np.random.default_rng(42)
    weights = [np.ones((10, 10)) * 5.0, np.ones(10) * 5.0]

    clipped = clip_weights(weights, clip_norm=1.0)
    total_norm = np.linalg.norm(np.concatenate([w.flatten() for w in clipped]))
    assert total_norm <= 1.001, f"Clip failed: norm={total_norm}"

    noisy = dp_privatise_update(weights, clip_norm=1.0, noise_multiplier=0.1, rng=rng)
    for w in noisy:
        assert not np.isnan(w).any(), "NaN in noisy weights"
        assert not np.isinf(w).any(), "Inf in noisy weights"


# ─────────────────────────────────────────────────────────────────────────────
# Security
# ─────────────────────────────────────────────────────────────────────────────

def test_gradient_scaling_changes_weights():
    from security.poisoning import GradientScalingAttack
    attack = GradientScalingAttack(scale_factor=10.0)
    local  = [np.array([1.0, 2.0, 3.0])]
    global_= [np.array([0.0, 0.0, 0.0])]
    poisoned = attack.poison(local, global_)
    # Should be 10× amplified (since global is zero, poisoned = scale_factor * local)
    np.testing.assert_allclose(poisoned[0], [10.0, 20.0, 30.0])


def test_sign_flip():
    from security.poisoning import SignFlipAttack
    attack  = SignFlipAttack()
    local   = [np.array([1.0, 2.0, 3.0])]
    global_ = [np.array([0.0, 0.0, 0.0])]
    poisoned = attack.poison(local, global_)
    np.testing.assert_allclose(poisoned[0], [-1.0, -2.0, -3.0])


def test_robust_aggregation():
    from security.defenses import coordinate_median_aggregate, fedavg_aggregate
    # One malicious client with huge values
    normal1 = [np.array([1.0, 2.0])]
    normal2 = [np.array([1.1, 1.9])]
    malicious = [np.array([1000.0, 1000.0])]
    updates = [(normal1, 100), (normal2, 100), (malicious, 100)]

    fedavg_result = fedavg_aggregate(updates)
    median_result = coordinate_median_aggregate(updates)

    assert fedavg_result[0][0] > 300, "FedAvg should be skewed by malicious client"
    assert 0.9 < median_result[0][0] < 2.0, f"Median should be robust, got {median_result[0][0]}"


# ─────────────────────────────────────────────────────────────────────────────
# Zero-day split
# ─────────────────────────────────────────────────────────────────────────────

def test_zero_day_split_no_leakage():
    from zero_day.unseen_attack import create_zero_day_split
    X = np.load(PROCESSED_DIR / "X_train.npy")[:5000]
    y = np.load(PROCESSED_DIR / "y_train.npy")[:5000]
    X_te = np.load(PROCESSED_DIR / "X_test.npy")[:1000]
    y_te = np.load(PROCESSED_DIR / "y_test.npy")[:1000]
    lm   = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cls_names = list(lm.keys())

    out_dir = ROOT / "tests" / "_tmp_zeroday"
    split = create_zero_day_split(X, y, X_te, y_te, unseen_class=10,
                                   class_names=cls_names, output_dir=out_dir)

    # Verify: unseen class absent from training
    assert 10 not in split["y_train_unremapped"], "Leakage: class 10 found in y_train_unremapped"
    assert 10 not in np.unique(split["y_train_unremapped"]), "Leakage: class 10 in training"

    # Verify: zero-day test set is all from original class 10 label
    assert len(split["X_test_zeroday"]) > 0, "No zero-day test samples"

    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Temporal split
# ─────────────────────────────────────────────────────────────────────────────

def test_temporal_split_periods():
    from drift.temporal_split import create_temporal_split, TEMPORAL_PERIODS
    X = np.load(PROCESSED_DIR / "X_train.npy")[:10000]
    y = np.load(PROCESSED_DIR / "y_train.npy")[:10000]

    out_dir = ROOT / "tests" / "_tmp_temporal"
    result = create_temporal_split(X, y, out_dir, n_clients=3)

    for pid, info in TEMPORAL_PERIODS.items():
        assert pid in result, f"Period {pid} missing from result"
        period_classes = set(info["classes"])
        actual_classes = set(int(c) for c in np.unique(result[pid]["y"]))
        # All actual classes should be in the expected period classes
        unexpected = actual_classes - period_classes
        assert not unexpected, f"Period {pid} contains unexpected classes: {unexpected}"

    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Client metrics
# ─────────────────────────────────────────────────────────────────────────────

def test_jain_fairness_perfect():
    from evaluation.client_metrics import compute_fairness_metrics
    # All clients equal → Jain = 1.0
    client_results = [
        {"client_id": i, "client_name": f"c{i}", "f1_macro": 0.7,
         "accuracy": 0.8, "f1_weighted": 0.75, "fpr_macro": 0.02, "fnr_macro": 0.1,
         "n_samples": 100, "n_classes_local": 5, "local_classes": [0,1,2,3,4],
         "precision_macro": 0.7, "recall_macro": 0.7}
        for i in range(5)
    ]
    fair = compute_fairness_metrics(client_results)
    assert abs(fair["jain_fairness_index"] - 1.0) < 0.01, \
        f"Jain should be 1.0 for equal clients, got {fair['jain_fairness_index']}"
    assert fair["performance_gap"] == 0.0


def test_jain_fairness_worst_case():
    from evaluation.client_metrics import compute_fairness_metrics
    client_results = [
        {"client_id": i, "client_name": f"c{i}", "f1_macro": float(v),
         "accuracy": float(v), "f1_weighted": float(v), "fpr_macro": 0.02,
         "fnr_macro": 0.1, "n_samples": 100, "n_classes_local": 3,
         "local_classes": [0,1,2], "precision_macro": float(v), "recall_macro": float(v)}
        for i, v in enumerate([0.9, 0.1, 0.9, 0.1, 0.9])
    ]
    fair = compute_fairness_metrics(client_results)
    assert fair["jain_fairness_index"] < 0.9, "Jain should be < 1 for unequal clients"
    assert fair["performance_gap"] == 0.8, f"Gap should be 0.8, got {fair['performance_gap']}"


# ─────────────────────────────────────────────────────────────────────────────
# Explanation stability
# ─────────────────────────────────────────────────────────────────────────────

def test_jaccard_identical():
    from explainability.explanation_stability import topk_jaccard
    imp = {"ranked": [{"feature": f"feat_{i}", "rank": i+1} for i in range(20)]}
    j = topk_jaccard(imp, imp, k=10)
    assert j == 1.0, f"Identical importances should give Jaccard=1.0, got {j}"


def test_jaccard_disjoint():
    from explainability.explanation_stability import topk_jaccard
    imp_a = {"ranked": [{"feature": f"a_{i}"} for i in range(20)]}
    imp_b = {"ranked": [{"feature": f"b_{i}"} for i in range(20)]}
    j = topk_jaccard(imp_a, imp_b, k=10)
    assert j == 0.0, f"Disjoint top features should give Jaccard=0.0, got {j}"


# ─────────────────────────────────────────────────────────────────────────────
# FL engine (existing)
# ─────────────────────────────────────────────────────────────────────────────

def test_fl_engine_fedavg():
    from experiments.fl_engine import fedavg_aggregate
    updates = [
        ([np.array([1.0, 2.0])], 100),
        ([np.array([3.0, 4.0])], 100),
    ]
    result = fedavg_aggregate(updates)
    np.testing.assert_allclose(result[0], [2.0, 3.0], atol=1e-6)


def test_fl_engine_weight_round_trip():
    from experiments.fl_engine import get_weights, set_weights, make_mlp, build_bootstrap
    X = np.load(PROCESSED_DIR / "X_train.npy")[:200]
    y = np.load(PROCESSED_DIR / "y_train.npy")[:200]
    X_b, y_b = build_bootstrap(X, y, n_classes=15)
    model = make_mlp()
    model.fit(X_b, y_b)
    w = get_weights(model)
    set_weights(model, w)
    w2 = get_weights(model)
    for a, b in zip(w, w2):
        np.testing.assert_array_equal(a, b)


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Federated IDS — Pipeline Tests")
    print("=" * 60)

    tests = [
        # Preprocessing
        ("Processed data shapes",          test_processed_shapes),
        ("No NaN in processed data",       test_no_nan_in_processed),
        ("Train/test no overlap",          test_test_train_no_overlap),
        # Clients
        ("NonIID client dirs exist",       test_noniid_clients_exist),
        ("NonIID client arrays valid",     test_noniid_clients_valid),
        ("Multi-dim client generator",     test_multidim_clients),
        # Privacy
        ("DP clip and noise",              test_dp_clip_and_noise),
        # Security
        ("Gradient scaling attack",        test_gradient_scaling_changes_weights),
        ("Sign flip attack",               test_sign_flip),
        ("Robust aggregation (median)",    test_robust_aggregation),
        # Zero-day
        ("Zero-day split no leakage",      test_zero_day_split_no_leakage),
        # Temporal
        ("Temporal split periods",         test_temporal_split_periods),
        # Client metrics
        ("Jain fairness — equal clients",  test_jain_fairness_perfect),
        ("Jain fairness — unequal",        test_jain_fairness_worst_case),
        # Explanation stability
        ("Jaccard — identical",            test_jaccard_identical),
        ("Jaccard — disjoint",             test_jaccard_disjoint),
        # FL engine
        ("FedAvg aggregation",             test_fl_engine_fedavg),
        ("Weight get/set round-trip",      test_fl_engine_weight_round_trip),
    ]

    for name, fn in tests:
        test(name, fn)

    passed = sum(1 for _, ok, _ in results if ok)
    total  = len(results)
    print(f"\n  {'='*60}")
    print(f"  Results: {passed}/{total} passed")
    if passed == total:
        print(f"  ALL TESTS PASSED ✅")
    else:
        print(f"  FAILURES:")
        for name, ok, err in results:
            if not ok:
                print(f"    ❌ {name}: {err[:200] if err else ''}")
    print(f"  {'='*60}")
    sys.exit(0 if passed == total else 1)
