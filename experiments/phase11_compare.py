"""
experiments/phase11_compare.py
================================
Phase 11 — Comprehensive Comparison: Centralized vs Federated

Runs / loads all four experiments and produces a unified comparison:

  Experiment A — Centralized Random Forest (load existing results)
  Experiment B — FL with IID data   (run FedAvg on equal shards)
  Experiment C — FL with Non-IID data (load existing Phase 9 results)
  Experiment D — FL with FedProx on Non-IID data (run FedProx)

Metrics compared:
  Accuracy, Precision, Recall, F1 (macro/weighted),
  FPR, FNR, Training time, Communication cost

Outputs saved to results/comparison/:
  experiment_comparison.json
  comparison_table.txt
  comparison_plot.png        (4-panel round curves + bar chart)

Usage:
  python experiments/phase11_compare.py
  python experiments/phase11_compare.py --n-rounds 10 --local-epochs 5

Author: Federated-IDS Project – Phase 11
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (
    compute_metrics,
    plot_confusion_matrix,
    print_metrics_summary,
    save_metrics,
)
from experiments.fl_engine import (
    create_iid_split,
    run_fl_simulation,
)

PROCESSED_DIR  = ROOT / "dataset" / "processed"
RESULTS_DIR    = ROOT / "results"
COMPARISON_DIR = RESULTS_DIR / "comparison"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 11 – 4-Experiment Comparison")
    p.add_argument("--n-rounds",     type=int,   default=10)
    p.add_argument("--local-epochs", type=int,   default=5)
    p.add_argument("--n-clients",    type=int,   default=5)
    p.add_argument("--mu",           type=float, default=0.01, help="FedProx μ")
    p.add_argument("--random-state", type=int,   default=42)
    p.add_argument("--skip-b",       action="store_true", help="Skip Exp B if already done")
    p.add_argument("--skip-d",       action="store_true", help="Skip Exp D if already done")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_client_data(data_root: Path, n_clients: int):
    client_data = []
    for cid in range(n_clients):
        cdir = data_root / f"client_{cid}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        meta = json.load(open(cdir / "metadata.json")) if (cdir / "metadata.json").exists() else {}
        name = meta.get("name", f"client_{cid}")
        print(f"    client_{cid} [{name}]: {len(X):,} samples")
        client_data.append((X, y))
    return client_data


def load_existing_metrics(path: Path) -> dict:
    if path.exists():
        return json.load(open(path))
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Experiment A — Centralized (load)
# ─────────────────────────────────────────────────────────────────────────────

def experiment_a(results_dir: Path) -> dict:
    print("\n" + "="*65)
    print("  EXPERIMENT A — Centralized Random Forest")
    print("="*65)
    metrics_path = RESULTS_DIR / "centralized" / "random_forest_metrics.json"
    m = load_existing_metrics(metrics_path)
    if not m:
        print("  ⚠️  No centralized results found — run phase7_centralized.py first")
        return {}
    print(f"  Loaded from: {metrics_path}")
    print(f"  Accuracy:    {m.get('accuracy', 'N/A'):.4f}")
    print(f"  F1 (macro):  {m.get('f1_macro', 'N/A'):.4f}")
    print(f"  FPR (macro): {m.get('fpr_macro', 'N/A'):.4f}")
    print(f"  Train time:  {m.get('train_time_s', 'N/A')}s")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Experiment B — FL IID
# ─────────────────────────────────────────────────────────────────────────────

def experiment_b(
    X_train, y_train, X_test, y_test, class_names, sample_w,
    n_clients, n_rounds, local_epochs, random_state, results_dir, skip
) -> dict:
    print("\n" + "="*65)
    print("  EXPERIMENT B — Federated Learning (IID Data)")
    print("="*65)

    iid_dir = PROCESSED_DIR / "federated" / "iid"
    b_dir   = results_dir / "fl_iid"

    if skip and (b_dir / "fl_final_metrics.json").exists():
        print("  Skipping (--skip-b set, results exist)")
        return load_existing_metrics(b_dir / "fl_final_metrics.json")

    # Create IID split if needed
    if not (iid_dir / f"client_{n_clients-1}").exists():
        print("\n  Creating IID client split ...")
        create_iid_split(X_train, y_train, n_clients, iid_dir, random_state)
    else:
        print(f"\n  IID split already exists at {iid_dir}")

    # Load client data
    print("\n  Loading IID client datasets ...")
    client_data = load_client_data(iid_dir, n_clients)

    result = run_fl_simulation(
        client_data     = client_data,
        X_test          = X_test,
        y_test          = y_test,
        class_names     = class_names,
        sample_weights  = sample_w,
        run_dir         = b_dir,
        n_rounds        = n_rounds,
        local_epochs    = local_epochs,
        algorithm       = "fedavg",
        random_state    = random_state,
        experiment_label= "Exp B – FL IID FedAvg",
    )
    return result["final_metrics"]


# ─────────────────────────────────────────────────────────────────────────────
# Experiment C — FL Non-IID (load)
# ─────────────────────────────────────────────────────────────────────────────

def experiment_c(results_dir: Path) -> dict:
    print("\n" + "="*65)
    print("  EXPERIMENT C — Federated Learning (Non-IID, FedAvg)")
    print("="*65)
    metrics_path = RESULTS_DIR / "federated" / "research_noniid" / "fl_final_metrics.json"
    m = load_existing_metrics(metrics_path)
    if not m:
        print("  ⚠️  No Non-IID FL results found — run run_fl_sklearn.py first")
        return {}
    print(f"  Loaded from: {metrics_path}")
    print(f"  Accuracy:    {m.get('accuracy', 'N/A'):.4f}")
    print(f"  F1 (macro):  {m.get('f1_macro', 'N/A'):.4f}")
    print(f"  Best round:  {m.get('best_round', 'N/A')} (F1={m.get('best_f1_macro', 'N/A'):.4f})")
    print(f"  FL time:     {m.get('total_fl_time_s', 'N/A')}s")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Experiment D — FedProx Non-IID
# ─────────────────────────────────────────────────────────────────────────────

def experiment_d(
    X_test, y_test, class_names, sample_w,
    n_clients, n_rounds, local_epochs, mu, random_state, results_dir, skip
) -> dict:
    print("\n" + "="*65)
    print(f"  EXPERIMENT D — FL Non-IID with FedProx (μ={mu})")
    print("="*65)

    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    d_dir      = results_dir / "fl_fedprox"

    if skip and (d_dir / "fl_final_metrics.json").exists():
        print("  Skipping (--skip-d set, results exist)")
        return load_existing_metrics(d_dir / "fl_final_metrics.json")

    print("\n  Loading Non-IID client datasets ...")
    client_data = load_client_data(noniid_dir, n_clients)

    result = run_fl_simulation(
        client_data     = client_data,
        X_test          = X_test,
        y_test          = y_test,
        class_names     = class_names,
        sample_weights  = sample_w,
        run_dir         = d_dir,
        n_rounds        = n_rounds,
        local_epochs    = local_epochs,
        algorithm       = "fedprox",
        mu              = mu,
        random_state    = random_state,
        experiment_label= f"Exp D – FL Non-IID FedProx μ={mu}",
    )
    return result["final_metrics"]


# ─────────────────────────────────────────────────────────────────────────────
# Comparison report
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison(experiments: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name, m in experiments.items():
        if not m:
            continue
        summary[name] = {
            "accuracy":          m.get("accuracy"),
            "precision_macro":   m.get("precision_macro"),
            "recall_macro":      m.get("recall_macro"),
            "f1_macro":          m.get("f1_macro"),
            "f1_weighted":       m.get("f1_weighted"),
            "fpr_macro":         m.get("fpr_macro"),
            "fnr_macro":         m.get("fnr_macro"),
            "train_time_s":      m.get("train_time_s") or m.get("total_fl_time_s"),
            "total_comm_mb":     round(m.get("total_comm_bytes", 0) / 1e6, 2),
            "raw_data_shared":   "Yes" if "Centralized" in name else "No",
            "best_round":        m.get("best_round"),
            "best_f1_macro":     m.get("best_f1_macro"),
        }

    with open(output_dir / "experiment_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plain text comparison table
    hdr = f"{'Experiment':<35} {'Acc':>6} {'F1-M':>6} {'F1-W':>6} {'FPR':>6} {'FNR':>6} {'Time(s)':>8} {'Comm(MB)':>9}"
    sep = "─" * len(hdr)
    lines = ["\n  PHASE 11 — EXPERIMENT COMPARISON", f"  {sep}", f"  {hdr}", f"  {sep}"]
    for name, vals in summary.items():
        acc  = f"{vals['accuracy']:.4f}"   if vals['accuracy']  is not None else "N/A"
        f1m  = f"{vals['f1_macro']:.4f}"   if vals['f1_macro']  is not None else "N/A"
        f1w  = f"{vals['f1_weighted']:.4f}" if vals['f1_weighted'] is not None else "N/A"
        fpr  = f"{vals['fpr_macro']:.4f}"  if vals['fpr_macro'] is not None else "N/A"
        fnr  = f"{vals['fnr_macro']:.4f}"  if vals['fnr_macro'] is not None else "N/A"
        tt   = f"{vals['train_time_s']:.1f}" if vals['train_time_s'] is not None else "N/A"
        comm = f"{vals['total_comm_mb']:.2f}" if vals['total_comm_mb'] is not None else "N/A"
        lines.append(f"  {name:<35} {acc:>6} {f1m:>6} {f1w:>6} {fpr:>6} {fnr:>6} {tt:>8} {comm:>9}")
    lines.append(f"  {sep}")
    table = "\n".join(lines)
    print(table)
    with open(output_dir / "comparison_table.txt", "w") as f:
        f.write(table)

    # Comparison plots
    _plot_comparison(summary, experiments, output_dir)
    print(f"\n  Comparison saved → {output_dir}")


def _plot_comparison(summary: dict, experiments: dict, output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    names  = list(summary.keys())
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Phase 11 — Centralized vs Federated Comparison", fontsize=14, fontweight="bold")

    metrics_to_plot = [
        ("accuracy",    "Accuracy",     axes[0]),
        ("f1_macro",    "F1-score (macro)", axes[1]),
        ("fpr_macro",   "FPR (macro)",  axes[2]),
    ]

    for metric, ylabel, ax in metrics_to_plot:
        vals = [summary[n].get(metric, 0) or 0 for n in names]
        bars = ax.bar(range(len(names)), vals,
                      color=colors[:len(names)], alpha=0.85, edgecolor="white", linewidth=1.2)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.split("–")[-1].strip() for n in names],
                           rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, max(vals) * 1.2 + 0.01)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel(ylabel)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "comparison_plot.png", dpi=150, bbox_inches="tight")
    print(f"  Comparison plot → {output_dir / 'comparison_plot.png'}")
    plt.close(fig)

    # Round curves overlay (B, C, D)
    _plot_round_curves(experiments, output_dir)


def _plot_round_curves(experiments: dict, output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    round_data = {}
    labels_to_check = {
        "Exp B – FL IID":       RESULTS_DIR / "comparison" / "fl_iid" / "fl_round_metrics.json",
        "Exp C – FL Non-IID":   RESULTS_DIR / "federated" / "research_noniid" / "fl_round_metrics.json",
        "Exp D – FL FedProx":   RESULTS_DIR / "comparison" / "fl_fedprox" / "fl_round_metrics.json",
    }
    for label, path in labels_to_check.items():
        if path.exists():
            round_data[label] = json.load(open(path))

    if not round_data:
        return

    colors = {"Exp B – FL IID": "#4CAF50", "Exp C – FL Non-IID": "#FF9800",
              "Exp D – FL FedProx": "#E91E63"}
    markers = {"Exp B – FL IID": "o", "Exp C – FL Non-IID": "s", "Exp D – FL FedProx": "^"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("FL Round Progression – Exp B vs C vs D", fontsize=14, fontweight="bold")

    for metric, ylabel, ax in [("accuracy", "Accuracy", axes[0]),
                                 ("f1_macro", "F1-macro", axes[1]),
                                 ("fpr_macro", "FPR (macro)", axes[2])]:
        for label, rounds in round_data.items():
            xs = [r["round"] for r in rounds]
            ys = [r.get(metric, 0) for r in rounds]
            ax.plot(xs, ys, marker=markers.get(label, "o"),
                    color=colors.get(label, "gray"), label=label,
                    linewidth=2, markersize=5)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "round_curves_comparison.png", dpi=150, bbox_inches="tight")
    print(f"  Round curves → {output_dir / 'round_curves_comparison.png'}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    # Shared data
    lm          = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw          = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    print("\nLoading shared datasets ...")
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    experiments = {}

    # ── A ─────────────────────────────────────────────────────────────────────
    experiments["A – Centralized RF"] = experiment_a(COMPARISON_DIR)

    # ── B ─────────────────────────────────────────────────────────────────────
    experiments["B – FL IID FedAvg"] = experiment_b(
        X_train, y_train, X_test, y_test, class_names, sample_w,
        args.n_clients, args.n_rounds, args.local_epochs,
        args.random_state, COMPARISON_DIR, args.skip_b,
    )

    # ── C ─────────────────────────────────────────────────────────────────────
    experiments["C – FL Non-IID FedAvg"] = experiment_c(COMPARISON_DIR)

    # ── D ─────────────────────────────────────────────────────────────────────
    experiments["D – FL Non-IID FedProx"] = experiment_d(
        X_test, y_test, class_names, sample_w,
        args.n_clients, args.n_rounds, args.local_epochs,
        args.mu, args.random_state, COMPARISON_DIR, args.skip_d,
    )

    # ── Comparison ────────────────────────────────────────────────────────────
    build_comparison(experiments, COMPARISON_DIR)

    print(f"\n{'='*65}")
    print("  Phase 11 COMPLETE ✅")
    print(f"  Results → {COMPARISON_DIR}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
