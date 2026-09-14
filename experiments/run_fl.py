"""
experiments/run_fl.py
======================
Phase 9 — Federated Learning Orchestrator

Runs a complete FL simulation using Flower's in-process simulation mode.
No network sockets are used — all clients and the server run in the same
Python process, making this fully reproducible without infrastructure setup.

Workflow (per round):
  1. Server sends global model weights to all sampled clients.
  2. Each client runs local_epochs of SGD on its private dataset.
  3. Clients return (updated_weights, n_samples, metrics) to the server.
  4. Server performs weighted FedAvg aggregation.
  5. Global model is evaluated on the held-out test set.
  6. Repeat for n_rounds.

After training:
  - Best global model is saved.
  - Per-round metric curve is plotted.
  - Final comprehensive report is generated.

Usage:
  python experiments/run_fl.py
  python experiments/run_fl.py --n-rounds 20 --local-epochs 5
  python experiments/run_fl.py --data-mode research_noniid

Author: Federated-IDS Project – Phase 9
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import flwr as fl

from clients.fl_client import make_client_fn
from models.ids_net import IDSNet, get_model_weights
from server.fl_server import IDSFedAvgStrategy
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
    p = argparse.ArgumentParser(description="Phase 9 – FL Simulation")
    p.add_argument("--data-mode",    default="research_noniid",
                   choices=["research_noniid", "iid", "non_iid"],
                   help="Which federated data split to use")
    p.add_argument("--n-rounds",     type=int, default=10,   help="FL rounds")
    p.add_argument("--local-epochs", type=int, default=3,    help="Local epochs per round")
    p.add_argument("--batch-size",   type=int, default=512)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--n-clients",    type=int, default=5,    help="Total clients")
    p.add_argument("--fraction-fit", type=float, default=1.0,
                   help="Fraction of clients sampled per round")
    p.add_argument("--device",       default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


def get_data_root(data_mode: str) -> Path:
    mapping = {
        "research_noniid": PROCESSED_DIR / "federated" / "research_noniid",
        "iid":             PROCESSED_DIR / "federated" / "iid",
        "non_iid":         PROCESSED_DIR / "federated" / "non_iid",
    }
    return mapping[data_mode]


def load_metadata():
    lm           = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw           = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names  = list(lm.keys())
    n_classes    = len(class_names)
    n_features   = 77  # from Phase 5
    return class_names, n_classes, n_features, cw


def main():
    args = parse_args()
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)

    run_dir = RESULTS_DIR / args.data_mode
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Phase 9 — Federated Learning Simulation (Flower)")
    print("=" * 65)
    print(f"  Data mode     : {args.data_mode}")
    print(f"  FL rounds     : {args.n_rounds}")
    print(f"  Local epochs  : {args.local_epochs}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  LR            : {args.lr}")
    print(f"  Clients       : {args.n_clients}")
    print(f"  Fraction fit  : {args.fraction_fit}")
    print(f"  Device        : {args.device}")
    print("=" * 65)

    # ── Metadata ─────────────────────────────────────────────────────────────
    class_names, n_classes, n_features, class_weights = load_metadata()
    data_root = get_data_root(args.data_mode)

    # Verify client directories exist
    for cid in range(args.n_clients):
        cdir = data_root / f"client_{cid}"
        if not cdir.exists():
            print(f"  ⚠️  Client directory missing: {cdir}")
            print(f"  Run experiments/phase6_create_noniid.py first.")
            sys.exit(1)

    # ── Test set (server-side only) ───────────────────────────────────────────
    print("\nLoading test set ...")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    print(f"  Test set: {len(X_test):,} samples")

    # ── Global model + initial weights ───────────────────────────────────────
    global_model = IDSNet(n_features=n_features, n_classes=n_classes)
    init_weights = get_model_weights(global_model)
    init_params  = fl.common.ndarrays_to_parameters(init_weights)

    # ── Strategy ─────────────────────────────────────────────────────────────
    strategy = IDSFedAvgStrategy(
        global_model          = global_model,
        X_test                = X_test,
        y_test                = y_test,
        class_names           = class_names,
        results_dir           = str(run_dir),
        # FedAvg base params
        fraction_fit          = args.fraction_fit,
        fraction_evaluate     = 0.0,      # disable client-side eval to save time
        min_fit_clients       = args.n_clients,
        min_evaluate_clients  = args.n_clients,
        min_available_clients = args.n_clients,
        initial_parameters    = init_params,
        fit_metrics_aggregation_fn=weighted_avg_metrics,
    )

    # ── Client factory ────────────────────────────────────────────────────────
    client_fn = make_client_fn(
        data_root    = str(data_root),
        n_features   = n_features,
        n_classes    = n_classes,
        class_names  = class_names,
        class_weights= {int(k): float(v) for k, v in class_weights.items()},
        local_epochs = args.local_epochs,
        batch_size   = args.batch_size,
        lr           = args.lr,
        device       = args.device,
    )

    # ── Run simulation ────────────────────────────────────────────────────────
    print("\nStarting FL simulation ...")
    t_fl_start = time.perf_counter()

    history = fl.simulation.start_simulation(
        client_fn           = client_fn,
        num_clients         = args.n_clients,
        config              = fl.server.ServerConfig(num_rounds=args.n_rounds),
        strategy            = strategy,
        client_resources    = {"num_cpus": 1, "num_gpus": 0},
        ray_init_args       = {"ignore_reinit_error": True,
                               "include_dashboard": False,
                               "num_cpus": args.n_clients},
    )

    total_fl_time = time.perf_counter() - t_fl_start
    print(f"\n  FL simulation complete in {total_fl_time:.1f}s")

    # ── Final evaluation on test set ──────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  FINAL EVALUATION — Global Model on Held-out Test Set")
    print("=" * 65)

    y_pred_final = global_model.predict(X_test)
    final_metrics = compute_metrics(
        y_test, y_pred_final, class_names,
        label=f"FL Global Model ({args.data_mode}) – Final",
    )
    final_metrics["total_fl_time_s"]  = round(total_fl_time, 2)
    final_metrics["n_rounds"]         = args.n_rounds
    final_metrics["local_epochs"]     = args.local_epochs
    final_metrics["n_clients"]        = args.n_clients
    final_metrics["data_mode"]        = args.data_mode
    final_metrics["best_round"]       = strategy.best_round
    final_metrics["best_f1_macro"]    = strategy.best_f1
    final_metrics["phase"]            = "Phase 9 – Federated Learning"

    print_metrics_summary(final_metrics)
    save_metrics(final_metrics, str(run_dir / "fl_final_metrics.json"))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = np.array(final_metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm, class_names,
        title=f"FL Global Model – Confusion Matrix ({args.data_mode})",
        save_path=str(run_dir / "fl_confusion_matrix.png"),
        normalize=True,
    )

    # ── Per-round curves ──────────────────────────────────────────────────────
    round_metrics = strategy.get_round_summary()
    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    plot_fl_rounds(
        round_metrics,
        save_path=str(run_dir / "fl_round_curves.png"),
        title=f"Federated Learning – Per-Round Metrics ({args.data_mode})",
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═'*65}")
    print("  Phase 9 COMPLETE ✅")
    print(f"  Total FL time        : {total_fl_time:.1f}s")
    print(f"  Best round           : {strategy.best_round} (F1={strategy.best_f1:.4f})")
    print(f"  Final Accuracy       : {final_metrics['accuracy']:.4f}")
    print(f"  Final F1 (macro)     : {final_metrics['f1_macro']:.4f}")
    print(f"  Final FPR (macro)    : {final_metrics['fpr_macro']:.4f}")
    print(f"  Final FNR (macro)    : {final_metrics['fnr_macro']:.4f}")
    print(f"  Results saved to     : {run_dir}")
    print(f"{'═'*65}")


def weighted_avg_metrics(metrics):
    """
    Weighted average of client fit metrics.
    Called by Flower after each round's fit phase.
    """
    n_total = sum(n for n, _ in metrics)
    agg = {}
    for key in ["loss", "accuracy"]:
        vals = [n * m.get(key, 0.0) for n, m in metrics]
        agg[key] = sum(vals) / max(n_total, 1)
    return agg


if __name__ == "__main__":
    main()
