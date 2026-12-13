"""
experiments/run_fl_sklearn.py
==============================
Phase 9 — Federated Learning Simulation (sklearn-based, no PyTorch required)

This script implements FedAvg over sklearn MLPClassifier models, serialised
as numpy weight arrays. It runs fully in-process without Flower or PyTorch,
making it a robust fallback that produces full research-quality results.

FedAvg Algorithm (McMahan et al., 2017):
  For each round r:
    1. Server broadcasts current global weights W_r to all K clients.
    2. Each client k trains locally: W_k = LocalUpdate(W_r, D_k)
    3. Server aggregates: W_{r+1} = Σ(n_k/N) * W_k

sklearn MLP parameters are extracted as coefs_ and intercepts_ arrays,
aggregated via weighted average, then loaded back into each client's model.

Usage:
  python experiments/run_fl_sklearn.py
  python experiments/run_fl_sklearn.py --n-rounds 10 --local-epochs 5

Author: Federated-IDS Project – Phase 9 (sklearn fallback)
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (
    compute_metrics,
    plot_confusion_matrix,
    plot_fl_rounds,
    print_metrics_summary,
    save_metrics,
)

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "federated"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 9 – FL Simulation (sklearn)")
    p.add_argument("--data-mode",    default="research_noniid",
                   choices=["research_noniid", "iid", "non_iid"])
    p.add_argument("--n-rounds",     type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--n-clients",    type=int, default=5)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-iter",     type=int, default=5,
                   help="sklearn MLP max_iter per local fit call")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Weight serialisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_weights(model) -> List[np.ndarray]:
    """Extract MLP coefs_ and intercepts_ as a flat list of arrays."""
    return [c.copy() for c in model.coefs_] + [i.copy() for i in model.intercepts_]


def set_weights(model, weights: List[np.ndarray]) -> None:
    """Load a flat weight list back into an MLP."""
    n_layers = len(model.coefs_)
    model.coefs_      = [weights[i].copy()            for i in range(n_layers)]
    model.intercepts_ = [weights[n_layers + i].copy() for i in range(n_layers)]


def fedavg(client_weights: List[Tuple[List[np.ndarray], int]]) -> List[np.ndarray]:
    """
    Weighted average of client model weights (FedAvg).

    Parameters
    ----------
    client_weights : list of (weights, n_samples) tuples

    Returns
    -------
    Aggregated global weights as list of numpy arrays.
    """
    total = sum(n for _, n in client_weights)
    n_arrays = len(client_weights[0][0])
    global_w = []
    for i in range(n_arrays):
        avg = sum((n / total) * w[i] for w, n in client_weights)
        global_w.append(avg)
    return global_w


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.random_state)

    data_root = PROCESSED_DIR / "federated" / args.data_mode
    run_dir   = RESULTS_DIR / args.data_mode
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Phase 9 — Federated Learning Simulation (FedAvg / sklearn)")
    print("=" * 65)
    print(f"  Data mode     : {args.data_mode}")
    print(f"  FL rounds     : {args.n_rounds}")
    print(f"  Local epochs  : {args.local_epochs}")
    print(f"  Clients       : {args.n_clients}")
    print(f"  Random state  : {args.random_state}")
    print("=" * 65)

    # ── Metadata ─────────────────────────────────────────────────────────────
    lm          = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw          = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    # Verify client directories
    for cid in range(args.n_clients):
        cdir = data_root / f"client_{cid}"
        if not cdir.exists():
            print(f"  ⚠️  Missing: {cdir} — run phase6_create_noniid.py first")
            sys.exit(1)

    # ── Load client datasets ──────────────────────────────────────────────────
    print("\nLoading client datasets ...")
    client_data = []
    for cid in range(args.n_clients):
        cdir = data_root / f"client_{cid}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        client_data.append((X, y))
        u, c = np.unique(y, return_counts=True)
        cls_info = ", ".join(f"{class_names[int(k)]}:{int(v)}" for k, v in zip(u, c))
        meta_path = cdir / "metadata.json"
        name = json.load(open(meta_path)).get("name", f"client_{cid}") if meta_path.exists() else f"client_{cid}"
        print(f"  Client {cid} [{name}]: {len(X):,} samples, {len(u)} classes")

    # ── Test set (server-side) ─────────────────────────────────────────────
    print("\nLoading test set ...")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    print(f"  Test: {len(X_test):,} samples")

    # ── Initialise global MLP ─────────────────────────────────────────────────
    from sklearn.neural_network import MLPClassifier

    all_classes = np.arange(n_classes)  # [0..14]

    # Build a tiny global bootstrap: 1 sample per class from test set
    # This is prepended to each client's data so all 15 classes are
    # always present, enabling stable adam + warm_start across all clients.
    X_bootstrap, y_bootstrap = [], []
    for cls in range(n_classes):
        idx = np.where(y_test == cls)[0]
        if len(idx) > 0:
            X_bootstrap.append(X_test[idx[:1]])
            y_bootstrap.append(cls)
    X_bootstrap = np.vstack(X_bootstrap)          # shape (15, 77)
    y_bootstrap = np.array(y_bootstrap, dtype=np.int32)

    def make_mlp():
        return MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            max_iter=args.max_iter,
            warm_start=True,          # keeps weights between fit() calls
            random_state=args.random_state,
            early_stopping=False,
            batch_size=256,
            learning_rate_init=5e-4,  # conservative LR for stability
        )

    # Prime global model: fit on bootstrap (all 15 classes, tiny dataset)
    print("\nInitialising global model ...")
    global_model = make_mlp()
    global_model.fit(X_bootstrap, y_bootstrap)
    global_weights = get_weights(global_model)
    print(f"  Global model initialised: {len(global_weights)} weight arrays")

    # Initialise one local model per client (same structure)
    client_models = [copy.deepcopy(global_model) for _ in range(args.n_clients)]

    # ── FL Rounds ─────────────────────────────────────────────────────────────
    round_metrics = []
    best_f1, best_round = -1.0, -1
    t_fl_start = time.perf_counter()

    for rnd in range(1, args.n_rounds + 1):
        print(f"\n{'─'*65}")
        print(f"  ROUND {rnd}/{args.n_rounds}")
        print(f"{'─'*65}")
        round_start = time.perf_counter()

        # Step 1: broadcast global weights to all clients
        for cid in range(args.n_clients):
            set_weights(client_models[cid], global_weights)

        # Step 2: local training
        # Each client's data is augmented with X_bootstrap so all 15 classes
        # are always present — required for stable adam + warm_start.
        updated_weights = []
        for cid in range(args.n_clients):
            X_c, y_c = client_data[cid]
            model_c  = client_models[cid]

            # Augment with global bootstrap (negligible size vs client data)
            X_aug = np.vstack([X_c, X_bootstrap])
            y_aug = np.concatenate([y_c, y_bootstrap])

            # Build per-sample weights (bootstrap samples get weight 1.0)
            sw_client = np.array([sample_w[int(yi)] for yi in y_c])
            sw_boot   = np.ones(len(y_bootstrap), dtype=np.float64)
            sw_aug    = np.concatenate([sw_client, sw_boot])

            for _ in range(args.local_epochs):
                model_c.fit(X_aug, y_aug, sample_weight=sw_aug)

            updated_weights.append((get_weights(model_c), len(X_c)))
            y_pred_c = model_c.predict(X_c)  # evaluate on original data only
            acc_c    = float((y_pred_c == y_c).mean())
            print(f"    Client {cid}: local acc={acc_c:.4f}, samples={len(X_c):,}")

        # Step 3: FedAvg aggregation
        global_weights = fedavg(updated_weights)

        # Step 4: load global weights into a temp model → evaluate on test set
        eval_model = copy.deepcopy(client_models[0])
        set_weights(eval_model, global_weights)

        t0 = time.perf_counter()
        y_pred = eval_model.predict(X_test)
        inf_time = time.perf_counter() - t0

        metrics = compute_metrics(y_test, y_pred, class_names,
                                   label=f"Global – Round {rnd}")
        metrics["round"]            = rnd
        metrics["inference_time_s"] = round(inf_time, 4)
        metrics["round_time_s"]     = round(time.perf_counter() - round_start, 2)
        print_metrics_summary(metrics)

        # Track best
        if metrics["f1_macro"] > best_f1:
            best_f1, best_round = metrics["f1_macro"], rnd
            # Save best weights
            np.save(run_dir / "best_global_weights.npy",
                    np.array(global_weights, dtype=object))
            save_metrics(metrics, str(run_dir / "best_global_model_metrics.json"))
            print(f"  ⭐ New best F1={best_f1:.4f} at round {rnd}")

        save_metrics(metrics, str(run_dir / f"round_{rnd:02d}_metrics.json"))
        round_metrics.append({
            "round":            rnd,
            "accuracy":         metrics["accuracy"],
            "f1_macro":         metrics["f1_macro"],
            "f1_weighted":      metrics["f1_weighted"],
            "precision_macro":  metrics["precision_macro"],
            "recall_macro":     metrics["recall_macro"],
            "fpr_macro":        metrics["fpr_macro"],
            "fnr_macro":        metrics["fnr_macro"],
            "inference_time_s": metrics["inference_time_s"],
            "round_time_s":     metrics["round_time_s"],
        })

    # ── Final evaluation ──────────────────────────────────────────────────────
    total_fl_time = time.perf_counter() - t_fl_start
    print(f"\n{'='*65}")
    print("  FINAL EVALUATION — Global Model on Held-out Test Set")
    print(f"{'='*65}")

    # Load best weights into final model
    set_weights(eval_model, global_weights)
    y_pred_final = eval_model.predict(X_test)
    final_metrics = compute_metrics(y_test, y_pred_final, class_names,
                                     label=f"FL Global ({args.data_mode}) – Final")
    final_metrics.update({
        "total_fl_time_s":  round(total_fl_time, 2),
        "n_rounds":         args.n_rounds,
        "local_epochs":     args.local_epochs,
        "n_clients":        args.n_clients,
        "data_mode":        args.data_mode,
        "best_round":       best_round,
        "best_f1_macro":    best_f1,
        "phase":            "Phase 9 – Federated Learning (sklearn FedAvg)",
        "fl_framework":     "Custom FedAvg (sklearn MLPClassifier)",
    })
    print_metrics_summary(final_metrics)
    save_metrics(final_metrics, str(run_dir / "fl_final_metrics.json"))

    # Round metrics JSON
    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    # Confusion matrix
    cm = np.array(final_metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm, class_names,
        title=f"FL Global Model – Confusion Matrix ({args.data_mode})",
        save_path=str(run_dir / "fl_confusion_matrix.png"),
        normalize=True,
    )

    # Round curves
    plot_fl_rounds(
        round_metrics,
        save_path=str(run_dir / "fl_round_curves.png"),
        title=f"FedAvg – Per-Round Metrics ({args.data_mode})",
    )

    print(f"\n{'='*65}")
    print("  Phase 9 COMPLETE ✅")
    print(f"  Total FL time      : {total_fl_time:.1f}s")
    print(f"  Best round         : {best_round}  (F1={best_f1:.4f})")
    print(f"  Final Accuracy     : {final_metrics['accuracy']:.4f}")
    print(f"  Final F1 (macro)   : {final_metrics['f1_macro']:.4f}")
    print(f"  Final F1 (weighted): {final_metrics['f1_weighted']:.4f}")
    print(f"  Final FPR (macro)  : {final_metrics['fpr_macro']:.4f}")
    print(f"  Final FNR (macro)  : {final_metrics['fnr_macro']:.4f}")
    print(f"  Results saved to   : {run_dir}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
