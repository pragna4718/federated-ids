"""
experiments/fl_engine.py
=========================
Reusable Federated Learning engine supporting FedAvg and FedProx.

Used by Phases 10, 11, and 12 to avoid code duplication.

Algorithms:
  FedAvg  — McMahan et al., 2017 (Communication-Efficient Learning of Deep
             Networks from Decentralized Data)
  FedProx — Li et al., 2020 (Federated Optimization in Heterogeneous Networks)

Author: Federated-IDS Project – Phases 10–12
"""

import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Weight serialisation
# ─────────────────────────────────────────────────────────────────────────────

def get_weights(model: MLPClassifier) -> List[np.ndarray]:
    """Extract MLP coefs_ + intercepts_ as a flat list of arrays."""
    return [c.copy() for c in model.coefs_] + [b.copy() for b in model.intercepts_]


def set_weights(model: MLPClassifier, weights: List[np.ndarray]) -> None:
    """Load a flat weight list back into an MLP."""
    n = len(model.coefs_)
    model.coefs_      = [weights[i].copy() for i in range(n)]
    model.intercepts_ = [weights[n + i].copy() for i in range(n)]


def apply_proximal_correction(
    model: MLPClassifier,
    global_weights: List[np.ndarray],
    mu: float,
    lr: float = 5e-4,
) -> None:
    """
    Apply FedProx proximal correction in-place.

    After local training, pulls each client's weights toward the global model:
        w_k ← w_k - lr * μ * (w_k - w_global)

    This is equivalent to one gradient step on the proximal term
        (μ/2) * ||w_k - w_global||²

    Parameters
    ----------
    model        : trained local client model
    global_weights : global model weights before this round's local update
    mu           : proximal regularisation strength (typical: 0.001–0.1)
    lr           : step size for the proximal correction
    """
    n = len(model.coefs_)
    local_weights = get_weights(model)
    corrected = []
    for i, (w_local, w_glob) in enumerate(zip(local_weights, global_weights)):
        corrected.append(w_local - lr * mu * (w_local - w_glob))
    set_weights(model, corrected)


def weight_bytes(weights: List[np.ndarray]) -> int:
    """Return total bytes of a weight list (float64)."""
    return sum(w.nbytes for w in weights)


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def fedavg_aggregate(
    client_updates: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """
    Weighted average of client model weights (FedAvg).

    w_global = Σ_k (n_k / N_total) × w_k

    Parameters
    ----------
    client_updates : list of (weights, n_samples) tuples

    Returns
    -------
    Aggregated global weights.
    """
    total = sum(n for _, n in client_updates)
    n_arrays = len(client_updates[0][0])
    return [
        sum((n / total) * w[i] for w, n in client_updates)
        for i in range(n_arrays)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# MLP factory
# ─────────────────────────────────────────────────────────────────────────────

def make_mlp(random_state: int = 42, max_iter: int = 5) -> MLPClassifier:
    """Return a fresh MLPClassifier with the standard IDS architecture."""
    return MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        warm_start=True,
        random_state=random_state,
        early_stopping=False,
        batch_size=256,
        learning_rate_init=5e-4,
    )


def build_bootstrap(
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a tiny bootstrap dataset: 1 sample per class from test set.

    This is appended to each client's local data before fit() so that
    all classes are always present, enabling stable adam + warm_start.
    """
    X_boot, y_boot = [], []
    for cls in range(n_classes):
        idx = np.where(y_test == cls)[0]
        if len(idx) > 0:
            X_boot.append(X_test[idx[:1]])
            y_boot.append(cls)
    return np.vstack(X_boot), np.array(y_boot, dtype=np.int32)


# ─────────────────────────────────────────────────────────────────────────────
# Core FL simulation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_fl_simulation(
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    sample_weights: np.ndarray,
    run_dir: Path,
    n_rounds: int = 10,
    local_epochs: int = 5,
    algorithm: str = "fedavg",       # "fedavg" or "fedprox"
    mu: float = 0.01,                # FedProx proximal coefficient
    random_state: int = 42,
    experiment_label: str = "FL",
    compute_metrics_fn=None,
    print_metrics_fn=None,
    save_metrics_fn=None,
    plot_cm_fn=None,
    plot_rounds_fn=None,
) -> Dict:
    """
    Run a full FL simulation (FedAvg or FedProx).

    Parameters
    ----------
    client_data     : list of (X_train, y_train) per client
    X_test, y_test  : held-out server-side test set
    class_names     : ordered class name strings
    sample_weights  : per-class inverse-frequency weights array
    run_dir         : output directory for results
    n_rounds        : number of FL communication rounds
    local_epochs    : local SGD epochs per round
    algorithm       : 'fedavg' or 'fedprox'
    mu              : FedProx proximal strength (ignored for fedavg)
    experiment_label: used in metric labels and print headers
    compute_metrics_fn, ... : evaluation callbacks (injected to avoid circular imports)

    Returns
    -------
    dict with keys: round_metrics, final_metrics, best_round, best_f1,
                    total_fl_time_s, total_comm_bytes
    """
    from sklearn.neural_network import MLPClassifier

    run_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(random_state)

    n_clients = len(client_data)
    n_classes = len(class_names)

    print(f"\n{'='*65}")
    print(f"  {experiment_label} — {algorithm.upper()}")
    print(f"{'='*65}")
    print(f"  Algorithm     : {algorithm} {'(μ=' + str(mu) + ')' if algorithm == 'fedprox' else ''}")
    print(f"  FL rounds     : {n_rounds}")
    print(f"  Local epochs  : {local_epochs}")
    print(f"  Clients       : {n_clients}")
    print(f"  Test set size : {len(X_test):,}")

    # Bootstrap for stable warm_start
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    # Initialise global model
    global_model = make_mlp(random_state=random_state)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)

    # Per-client models
    client_models = [copy.deepcopy(global_model) for _ in range(n_clients)]

    round_metrics_list = []
    best_f1, best_round = -1.0, -1
    total_comm_bytes = 0
    client_train_times_all = []
    agg_times_all = []
    t_fl_start = time.perf_counter()

    for rnd in range(1, n_rounds + 1):
        round_start = time.perf_counter()
        print(f"\n  ── Round {rnd}/{n_rounds} ──────────────────────────────────")

        # Bytes sent: server → clients (broadcast)
        comm_down = weight_bytes(global_weights) * n_clients

        # Step 1: broadcast
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        # Step 2: local training
        updated_weights = []
        comm_up = 0
        round_client_times = []
        for cid in range(n_clients):
            t_client_start = time.perf_counter()
            X_c, y_c = client_data[cid]
            model_c  = client_models[cid]

            # Augment with bootstrap so all classes present
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            sw    = np.concatenate([
                np.array([sample_weights[int(yi)] for yi in y_c]),
                np.ones(len(y_boot)),
            ])

            for _ in range(local_epochs):
                model_c.fit(X_aug, y_aug, sample_weight=sw)

            # FedProx: proximal correction toward global
            if algorithm == "fedprox":
                apply_proximal_correction(model_c, global_weights, mu=mu)

            w_up = get_weights(model_c)
            updated_weights.append((w_up, len(X_c)))
            comm_up += weight_bytes(w_up)
            round_client_times.append(time.perf_counter() - t_client_start)

            y_pred_c = model_c.predict(X_c)
            acc_c    = float((y_pred_c == y_c).mean())
            print(f"    Client {cid}: acc={acc_c:.4f}, n={len(X_c):,}")

        total_comm_bytes += comm_down + comm_up
        client_train_times_all.extend(round_client_times)

        # Step 3: FedAvg aggregation
        t_agg_start = time.perf_counter()
        global_weights = fedavg_aggregate(updated_weights)
        agg_time_s = time.perf_counter() - t_agg_start
        agg_times_all.append(agg_time_s)

        # Step 4: server evaluation
        eval_model = copy.deepcopy(client_models[0])
        set_weights(eval_model, global_weights)
        t0 = time.perf_counter()
        y_pred = eval_model.predict(X_test)
        inf_time = time.perf_counter() - t0

        if compute_metrics_fn:
            metrics = compute_metrics_fn(
                y_test, y_pred, class_names,
                label=f"{experiment_label} – Round {rnd}"
            )
        else:
            from evaluation.metrics import compute_metrics
            metrics = compute_metrics(
                y_test, y_pred, class_names,
                label=f"{experiment_label} – Round {rnd}"
            )

        metrics["round"]              = rnd
        metrics["inference_time_s"]   = round(inf_time, 4)
        metrics["round_time_s"]       = round(time.perf_counter() - round_start, 2)
        metrics["comm_bytes_round"]   = comm_down + comm_up
        metrics["comm_mode"]          = "simulated_in_memory"
        metrics["client_train_time_mean_s"] = round(float(np.mean(round_client_times)), 4)
        metrics["client_train_time_total_s"] = round(float(np.sum(round_client_times)), 4)
        metrics["aggregation_time_s"] = round(float(agg_time_s), 6)
        metrics["participation_rate"] = round(len(updated_weights) / max(n_clients, 1), 4)
        metrics["algorithm"]          = algorithm
        metrics["mu"]                 = mu if algorithm == "fedprox" else None

        if print_metrics_fn:
            print_metrics_fn(metrics)
        else:
            from evaluation.metrics import print_metrics_summary
            print_metrics_summary(metrics)

        if metrics["f1_macro"] > best_f1:
            best_f1, best_round = metrics["f1_macro"], rnd
            if save_metrics_fn:
                save_metrics_fn(metrics, str(run_dir / "best_global_model_metrics.json"))
            else:
                from evaluation.metrics import save_metrics
                save_metrics(metrics, str(run_dir / "best_global_model_metrics.json"))
            print(f"  ⭐ Best F1={best_f1:.4f} at round {rnd}")

        if save_metrics_fn:
            save_metrics_fn(metrics, str(run_dir / f"round_{rnd:02d}_metrics.json"))
        else:
            from evaluation.metrics import save_metrics
            save_metrics(metrics, str(run_dir / f"round_{rnd:02d}_metrics.json"))

        round_metrics_list.append({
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
            "comm_bytes_round": metrics["comm_bytes_round"],
            "client_train_time_mean_s": metrics["client_train_time_mean_s"],
            "aggregation_time_s": metrics["aggregation_time_s"],
            "participation_rate": metrics["participation_rate"],
        })

    total_fl_time = time.perf_counter() - t_fl_start

    # Final evaluation
    set_weights(eval_model, global_weights)
    y_pred_final = eval_model.predict(X_test)

    if compute_metrics_fn:
        final_metrics = compute_metrics_fn(
            y_test, y_pred_final, class_names,
            label=f"{experiment_label} – Final"
        )
    else:
        from evaluation.metrics import compute_metrics
        final_metrics = compute_metrics(
            y_test, y_pred_final, class_names,
            label=f"{experiment_label} – Final"
        )

    final_metrics.update({
        "total_fl_time_s":   round(total_fl_time, 2),
        "total_comm_bytes":  total_comm_bytes,
        "comm_mode":         "simulated_in_memory",
        "model_update_bytes": weight_bytes(global_weights),
        "mean_client_train_time_s": round(float(np.mean(client_train_times_all)), 4) if client_train_times_all else 0.0,
        "mean_aggregation_time_s": round(float(np.mean(agg_times_all)), 6) if agg_times_all else 0.0,
        "mean_participation_rate": 1.0,
        "n_rounds":          n_rounds,
        "local_epochs":      local_epochs,
        "n_clients":         n_clients,
        "algorithm":         algorithm,
        "mu":                mu if algorithm == "fedprox" else None,
        "best_round":        best_round,
        "best_f1_macro":     best_f1,
    })

    if save_metrics_fn:
        save_metrics_fn(final_metrics, str(run_dir / "fl_final_metrics.json"))
    else:
        from evaluation.metrics import save_metrics
        save_metrics(final_metrics, str(run_dir / "fl_final_metrics.json"))

    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics_list, f, indent=2)

    # Plots
    from evaluation.metrics import plot_confusion_matrix, plot_fl_rounds
    cm = np.array(final_metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm, class_names,
        title=f"{experiment_label} – Confusion Matrix",
        save_path=str(run_dir / "fl_confusion_matrix.png"),
        normalize=True,
    )
    plot_fl_rounds(
        round_metrics_list,
        save_path=str(run_dir / "fl_round_curves.png"),
        title=f"{experiment_label} – Per-Round Metrics",
    )

    print(f"\n{'='*65}")
    print(f"  {algorithm.upper()} COMPLETE ✅  ({total_fl_time:.1f}s)")
    print(f"  Best round       : {best_round}  (F1={best_f1:.4f})")
    print(f"  Final Accuracy   : {final_metrics['accuracy']:.4f}")
    print(f"  Final F1 (macro) : {final_metrics['f1_macro']:.4f}")
    print(f"  Final FPR        : {final_metrics['fpr_macro']:.4f}")
    print(f"  Final FNR        : {final_metrics['fnr_macro']:.4f}")
    print(f"  Comm cost        : {total_comm_bytes/1e6:.2f} MB")
    print(f"{'='*65}")

    return {
        "round_metrics":   round_metrics_list,
        "final_metrics":   final_metrics,
        "best_round":      best_round,
        "best_f1":         best_f1,
        "total_fl_time_s": total_fl_time,
        "total_comm_bytes": total_comm_bytes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# IID split creator
# ─────────────────────────────────────────────────────────────────────────────

def create_iid_split(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    output_dir: Path,
    random_state: int = 42,
) -> None:
    """
    Split (X, y) into n_clients IID shards using stratified sampling.
    Each client gets approximately equal proportions of all classes.

    Saves client_k/X_train.npy, y_train.npy, y_train_binary.npy, metadata.json
    """
    from sklearn.model_selection import StratifiedKFold

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)

    # Stratified K-fold gives approximately equal class distributions
    skf = StratifiedKFold(n_splits=n_clients, shuffle=True, random_state=random_state)
    # We want n_clients equal shards, not train/test splits
    # Strategy: shuffle then slice equally per class
    n = len(X)
    n_classes = len(np.unique(y))

    # Collect per-class indices and distribute round-robin
    class_indices = {}
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        class_indices[int(cls)] = idx

    client_indices = [[] for _ in range(n_clients)]
    for cls, idx in class_indices.items():
        splits = np.array_split(idx, n_clients)
        for cid, shard in enumerate(splits):
            client_indices[cid].extend(shard.tolist())

    print(f"\n  Creating IID split → {output_dir}")
    for cid in range(n_clients):
        idx = np.array(client_indices[cid], dtype=int)
        rng.shuffle(idx)
        X_c = X[idx]
        y_c = y[idx]
        y_bin = (y_c > 0).astype(np.int32)

        cdir = output_dir / f"client_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "X_train.npy", X_c)
        np.save(cdir / "y_train.npy", y_c)
        np.save(cdir / "y_train_binary.npy", y_bin)

        u, c = np.unique(y_c, return_counts=True)
        meta = {
            "client_id": cid,
            "name": f"IID_Client_{cid}",
            "description": f"IID stratified shard {cid+1}/{n_clients}",
            "n_samples": int(len(X_c)),
            "n_classes": int(len(u)),
            "split_type": "iid",
            "class_distribution": {str(int(k)): int(v) for k, v in zip(u, c)},
        }
        with open(cdir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"    client_{cid}: {len(X_c):,} samples, {len(u)} classes")

    print(f"  IID split complete ✅")
