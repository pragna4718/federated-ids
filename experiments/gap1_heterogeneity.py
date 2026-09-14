"""
experiments/gap1_heterogeneity.py
====================================
Gap 1 — Multi-Dimensional Heterogeneity Experiment

Compares FL performance across 5 heterogeneity settings:

  IID              — equal stratified split (baseline)
  Label NonIID     — existing research_noniid split (label-only)
  Feature NonIID   — feature distribution shift only
  Quantity NonIID  — quantity imbalance only
  Multi-dim NonIID — all dimensions combined (label+feature+qty+temporal)

Metrics per experiment:
  Global: accuracy, F1-macro, F1-weighted, FPR, FNR
  Client: per-client F1, worst-client F1, Jain's index, performance gap
  Communication: total bytes, rounds-to-convergence

Hypothesis H1: Multi-dimensional Non-IID data significantly degrades
               standard FedAvg compared with IID FL.
Hypothesis H5: Global performance hides poor individual client performance.

Usage:
  python experiments/gap1_heterogeneity.py
  python experiments/gap1_heterogeneity.py --n-rounds 10 --seeds 42 123

Author: Federated-IDS Project – Gap 1
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (
    compute_metrics, plot_confusion_matrix,
    plot_fl_rounds, print_metrics_summary, save_metrics,
)
from evaluation.client_metrics import (
    compute_fairness_metrics, evaluate_all_clients,
    plot_client_f1_bar, plot_client_f1_rounds,
    print_client_metrics, save_client_metrics,
)
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights,
    make_mlp, set_weights, weight_bytes, create_iid_split,
)
from clients.heterogeneous import create_multidim_clients, heterogeneity_summary

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "gap1_heterogeneity"


def parse_args():
    p = argparse.ArgumentParser(description="Gap 1 – Multi-Dimensional Heterogeneity")
    p.add_argument("--n-rounds",     type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--n-clients",    type=int, default=5)
    p.add_argument("--seeds",        type=int, nargs="+", default=[42])
    p.add_argument("--smoke",        action="store_true",
                   help="Quick smoke test: 3 rounds, 2 seeds")
    return p.parse_args()


def load_base_data():
    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw = json.load(open(PROCESSED_DIR / "class_weights.json"))
    feats = json.load(open(PROCESSED_DIR / "features.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")
    return X_train, y_train, X_test, y_test, class_names, sample_w, feats


def run_one_experiment(
    name: str,
    client_data: List,
    client_names: List[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    sample_w: np.ndarray,
    n_rounds: int,
    local_epochs: int,
    run_dir: Path,
    seed: int,
) -> Dict:
    """Run a single FL experiment with client-level evaluation."""
    run_dir.mkdir(parents=True, exist_ok=True)
    n_clients = len(client_data)
    n_classes = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models  = [copy.deepcopy(global_model) for _ in range(n_clients)]

    round_metrics      = []
    round_client_data  = []   # for per-client round plot
    best_f1, best_rnd  = -1.0, -1
    total_comm = 0
    t_start    = time.perf_counter()

    for rnd in range(1, n_rounds + 1):
        # Broadcast
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        # Local training
        updated = []
        for cid in range(n_clients):
            X_c, y_c = client_data[cid]
            m = client_models[cid]
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            sw    = np.concatenate([
                np.array([sample_w[int(yi)] for yi in y_c]),
                np.ones(len(y_boot))
            ])
            for _ in range(local_epochs):
                m.fit(X_aug, y_aug, sample_weight=sw)
            w = get_weights(m)
            updated.append((w, len(X_c)))
            total_comm += weight_bytes(w) * 2  # up + down

        global_weights = fedavg_aggregate(updated)

        # Global eval
        eval_m = copy.deepcopy(client_models[0])
        set_weights(eval_m, global_weights)
        y_pred = eval_m.predict(X_test)
        gm = compute_metrics(y_test, y_pred, class_names,
                             label=f"{name} – Round {rnd}")
        gm["round"] = rnd

        # Client-level eval (Gap 3)
        client_results = evaluate_all_clients(eval_m, client_data, class_names, client_names)
        fairness       = compute_fairness_metrics(client_results)
        round_client_data.append(client_results)

        print(f"  Rnd {rnd:2d}: Acc={gm['accuracy']:.4f} F1={gm['f1_macro']:.4f} "
              f"| Worst-client F1={fairness.get('worst_client_f1',0):.4f} "
              f"Jain={fairness.get('jain_fairness_index',0):.3f}")

        if gm["f1_macro"] > best_f1:
            best_f1, best_rnd = gm["f1_macro"], rnd

        round_metrics.append({
            "round":             rnd,
            "accuracy":          gm["accuracy"],
            "f1_macro":          gm["f1_macro"],
            "f1_weighted":       gm["f1_weighted"],
            "fpr_macro":         gm["fpr_macro"],
            "fnr_macro":         gm["fnr_macro"],
            "worst_client_f1":   fairness.get("worst_client_f1", 0),
            "jain_index":        fairness.get("jain_fairness_index", 0),
            "performance_gap":   fairness.get("performance_gap", 0),
        })

    total_time = time.perf_counter() - t_start

    # Final client eval
    set_weights(eval_m, global_weights)
    y_pred_f = eval_m.predict(X_test)
    final_gm = compute_metrics(y_test, y_pred_f, class_names, label=f"{name} – Final")
    final_client = evaluate_all_clients(eval_m, client_data, class_names, client_names)
    final_fair   = compute_fairness_metrics(final_client)

    # Save round metrics
    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    # Save final metrics
    final_gm.update({
        "total_fl_time_s": round(total_time, 2),
        "total_comm_bytes": total_comm,
        "best_round": best_rnd,
        "best_f1_macro": best_f1,
        "experiment": name,
        "seed": seed,
    })
    save_metrics(final_gm, str(run_dir / "fl_final_metrics.json"))

    save_client_metrics(final_client, final_fair, str(run_dir / "client_metrics.json"))
    plot_client_f1_bar(final_client, title=f"{name} – Client F1",
                       save_path=str(run_dir / "client_f1_bar.png"))
    plot_client_f1_rounds(round_client_data, client_names,
                          title=f"{name} – Client F1 per Round",
                          save_path=str(run_dir / "client_f1_rounds.png"))
    plot_fl_rounds(round_metrics, save_path=str(run_dir / "fl_round_curves.png"),
                   title=f"{name} – Global Metrics per Round")
    cm = np.array(final_gm["confusion_matrix"])
    plot_confusion_matrix(cm, class_names, title=f"{name} – Confusion Matrix",
                          save_path=str(run_dir / "fl_confusion_matrix.png"))

    print(f"\n  {name}: F1={final_gm['f1_macro']:.4f} "
          f"Worst-client={final_fair.get('worst_client_f1',0):.4f} "
          f"Jain={final_fair.get('jain_fairness_index',0):.3f} "
          f"Time={total_time:.1f}s")

    return {
        "experiment": name,
        "accuracy":           final_gm["accuracy"],
        "f1_macro":           final_gm["f1_macro"],
        "f1_weighted":        final_gm["f1_weighted"],
        "fpr_macro":          final_gm["fpr_macro"],
        "fnr_macro":          final_gm["fnr_macro"],
        "worst_client_f1":    final_fair.get("worst_client_f1", 0),
        "mean_client_f1":     final_fair.get("mean_f1", 0),
        "jain_index":         final_fair.get("jain_fairness_index", 0),
        "performance_gap":    final_fair.get("performance_gap", 0),
        "total_fl_time_s":    round(total_time, 2),
        "total_comm_mb":      round(total_comm / 1e6, 2),
        "best_round":         best_rnd,
        "best_f1_macro":      best_f1,
    }


def _create_quantity_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    fractions: list,
    n_clients: int,
    random_state: int = 42,
) -> None:
    """
    Quantity-heterogeneous split: each client gets a different fraction
    of samples from EACH class (stratified).

    fractions[i] = proportion of each class's samples assigned to client i.
    Fractions are normalised to sum ≤ 1 so no data is duplicated.
    Clients with smaller fractions get fewer samples, demonstrating
    quantity heterogeneity while keeping the same label distribution.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)

    # Normalise fractions to sum to 1
    fracs = np.array(fractions[:n_clients], dtype=float)
    if fracs.sum() > 1.0:
        fracs = fracs / fracs.sum()

    classes = np.unique(y_train)
    client_X = [[] for _ in range(n_clients)]
    client_y = [[] for _ in range(n_clients)]

    for cls in classes:
        idx = np.where(y_train == cls)[0]
        rng.shuffle(idx)
        ptr = 0
        for cid, frac in enumerate(fracs):
            n_take = max(1, int(len(idx) * frac))
            chosen = idx[ptr: ptr + n_take]
            ptr += n_take
            if len(chosen) > 0:
                client_X[cid].extend(X_train[chosen].tolist())
                client_y[cid].extend(y_train[chosen].tolist())

    for cid in range(n_clients):
        X_c = np.array(client_X[cid], dtype=np.float64)
        y_c = np.array(client_y[cid], dtype=np.int32)
        perm = rng.permutation(len(X_c))
        X_c, y_c = X_c[perm], y_c[perm]
        cdir = output_dir / f"client_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "X_train.npy", X_c)
        np.save(cdir / "y_train.npy", y_c)
        np.save(cdir / "y_train_binary.npy", (y_c > 0).astype(np.int32))
        u, c = np.unique(y_c, return_counts=True)
        with open(cdir / "metadata.json", "w") as f:
            json.dump({
                "client_id": cid,
                "name": f"Qty_Client_{cid}",
                "n_samples": int(len(X_c)),
                "fraction": float(fracs[cid]),
                "n_classes": int(len(u)),
                "class_distribution": {str(int(k)): int(v) for k, v in zip(u, c)},
            }, f, indent=2)
        print(f"    Qty client_{cid}: {len(X_c):,} samples (frac={fracs[cid]:.2f})")


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds     = 3
        args.seeds        = [42]
        print("  SMOKE TEST MODE: 3 rounds, 1 seed")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test, class_names, sample_w, feats = load_base_data()

    print("=" * 65)
    print("  Gap 1 — Multi-Dimensional Heterogeneity Experiment")
    print("=" * 65)

    # ── Prepare all 5 client configurations ───────────────────────────────────

    # 1. IID
    iid_dir = PROCESSED_DIR / "federated" / "iid"
    if not (iid_dir / f"client_{args.n_clients - 1}").exists():
        create_iid_split(X_train, y_train, args.n_clients, iid_dir)
    iid_data = [(np.load(iid_dir / f"client_{c}" / "X_train.npy"),
                 np.load(iid_dir / f"client_{c}" / "y_train.npy"))
                for c in range(args.n_clients)]
    iid_names = [f"IID_Client_{c}" for c in range(args.n_clients)]

    # 2. Label NonIID (existing)
    label_dir  = PROCESSED_DIR / "federated" / "research_noniid"
    label_data = [(np.load(label_dir / f"client_{c}" / "X_train.npy"),
                   np.load(label_dir / f"client_{c}" / "y_train.npy"))
                  for c in range(args.n_clients)]
    label_names = []
    for c in range(args.n_clients):
        meta = json.load(open(label_dir / f"client_{c}" / "metadata.json"))
        label_names.append(meta.get("name", f"client_{c}"))

    # 3. Feature NonIID (feature shift only, no label/qty heterogeneity)
    feat_dir = PROCESSED_DIR / "federated" / "feature_noniid"
    if not (feat_dir / f"client_{args.n_clients - 1}").exists():
        from clients.heterogeneous import MULTI_DIM_PROFILES
        feat_profiles = {
            cid: {**p, "quantity_fraction": 1.0 / args.n_clients,
                       "primary_classes": list(range(15))}
            for cid, p in MULTI_DIM_PROFILES.items()
        }
        create_multidim_clients(X_train, y_train, feat_dir, feat_profiles)
    feat_data  = [(np.load(feat_dir / f"client_{c}" / "X_train.npy"),
                   np.load(feat_dir / f"client_{c}" / "y_train.npy"))
                  for c in range(args.n_clients) if (feat_dir / f"client_{c}").exists()]
    feat_names = [f"Feat_Client_{c}" for c in range(len(feat_data))]

    # 4. Quantity NonIID (different dataset sizes, same stratified label distribution)
    # Uses a proper stratified split with configurable size fractions.
    # Fractions: [0.40, 0.20, 0.60, 0.15, 0.05] → sizes differ 12×
    qty_dir = PROCESSED_DIR / "federated" / "quantity_noniid"
    qty_fractions = [0.40, 0.20, 0.60, 0.15, 0.05]
    qty_dir.mkdir(parents=True, exist_ok=True)
    if not (qty_dir / f"client_{args.n_clients - 1}").exists():
        _create_quantity_split(X_train, y_train, qty_dir, qty_fractions, args.n_clients)
    qty_data  = []
    qty_names = []
    for c in range(args.n_clients):
        cdir = qty_dir / f"client_{c}"
        if not cdir.exists():
            continue
        Xc = np.load(cdir / "X_train.npy")
        yc = np.load(cdir / "y_train.npy")
        if len(Xc) > 0:
            qty_data.append((Xc, yc))
            qty_names.append(f"Qty_Client_{c}")

    # 5. Multi-dimensional NonIID (all dimensions)
    multi_dir = PROCESSED_DIR / "federated" / "multi_noniid"
    if not (multi_dir / f"client_{args.n_clients - 1}").exists():
        create_multidim_clients(X_train, y_train, multi_dir)
    multi_data = [(np.load(multi_dir / f"client_{c}" / "X_train.npy"),
                   np.load(multi_dir / f"client_{c}" / "y_train.npy"))
                  for c in range(args.n_clients) if (multi_dir / f"client_{c}").exists()]
    multi_names_raw = []
    for c in range(len(multi_data)):
        meta_p = multi_dir / f"client_{c}" / "metadata.json"
        multi_names_raw.append(json.load(open(meta_p)).get("name", f"client_{c}")
                               if meta_p.exists() else f"client_{c}")

    experiments_cfg = [
        ("IID",           iid_data,   iid_names),
        ("Label_NonIID",  label_data, label_names),
        ("Feature_NonIID",feat_data,  feat_names),
        ("Qty_NonIID",    qty_data,   qty_names),
        ("Multi_NonIID",  multi_data, multi_names_raw),
    ]

    # ── Run across seeds ───────────────────────────────────────────────────────
    all_results_by_exp = {name: [] for name, _, _ in experiments_cfg}

    for seed in args.seeds:
        print(f"\n{'─'*65}")
        print(f"  SEED = {seed}")
        print(f"{'─'*65}")
        for exp_name, client_data, client_names in experiments_cfg:
            print(f"\n  ── Experiment: {exp_name} ──────────────────────────────")
            run_dir = RESULTS_DIR / exp_name / f"seed_{seed}"
            result  = run_one_experiment(
                exp_name, client_data, client_names,
                X_test, y_test, class_names, sample_w,
                args.n_rounds, args.local_epochs, run_dir, seed
            )
            all_results_by_exp[exp_name].append(result)

    # ── Aggregate across seeds ─────────────────────────────────────────────────
    summary = {}
    for exp_name, results in all_results_by_exp.items():
        if not results:
            continue
        metrics_to_agg = ["accuracy", "f1_macro", "f1_weighted", "fpr_macro",
                          "fnr_macro", "worst_client_f1", "jain_index", "performance_gap"]
        agg = {"experiment": exp_name, "n_seeds": len(results)}
        for m in metrics_to_agg:
            vals = [r[m] for r in results if m in r]
            if vals:
                agg[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{m}_std"]  = round(float(np.std(vals)),  4)
        summary[exp_name] = agg

    # ── Comparison table ───────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  GAP 1 — HETEROGENEITY COMPARISON RESULTS")
    print("=" * 75)
    hdr = f"  {'Experiment':<20} {'Acc':>7} {'F1-M':>7} {'FPR':>7} {'W-F1':>7} {'Jain':>7} {'Gap':>7}"
    print(hdr)
    print("  " + "─" * 65)
    for exp_name, agg in summary.items():
        print(f"  {exp_name:<20} "
              f"{agg.get('accuracy_mean',0):>7.4f} "
              f"{agg.get('f1_macro_mean',0):>7.4f} "
              f"{agg.get('fpr_macro_mean',0):>7.4f} "
              f"{agg.get('worst_client_f1_mean',0):>7.4f} "
              f"{agg.get('jain_index_mean',0):>7.4f} "
              f"{agg.get('performance_gap_mean',0):>7.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "heterogeneity_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    _plot_heterogeneity_comparison(summary, RESULTS_DIR)

    print(f"\n  Gap 1 COMPLETE ✅")
    print(f"  Results → {RESULTS_DIR}")


def _plot_heterogeneity_comparison(summary: Dict, out_dir: Path) -> None:
    """Bar chart comparing global F1, worst-client F1, and Jain index."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    names  = list(summary.keys())
    colors = ["#4CAF50", "#FF9800", "#2196F3", "#9C27B0", "#E91E63"]
    metrics = [
        ("f1_macro_mean",          "Global F1-macro"),
        ("worst_client_f1_mean",   "Worst-Client F1"),
        ("jain_index_mean",        "Jain Fairness Index"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Gap 1 — Heterogeneity vs FL Performance", fontsize=14, fontweight="bold")

    for ax, (metric, ylabel) in zip(axes, metrics):
        vals = [summary[n].get(metric, 0) for n in names]
        stds = [summary[n].get(metric.replace("_mean", "_std"), 0) for n in names]
        bars = ax.bar(range(len(names)), vals, yerr=stds if any(s > 0 for s in stds) else None,
                      color=colors[:len(names)], alpha=0.85, edgecolor="white",
                      capsize=4, linewidth=1.2)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel(ylabel)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "heterogeneity_comparison.png", dpi=150, bbox_inches="tight")
    print(f"  Heterogeneity comparison plot → {out_dir / 'heterogeneity_comparison.png'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
