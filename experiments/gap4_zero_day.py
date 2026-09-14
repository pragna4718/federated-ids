"""
experiments/gap4_zero_day.py
==============================
Gap 4 — Zero-Day Attack Detection Experiment

Evaluates FL models under genuinely unseen attacks (Leave-One-Attack-Out).

Experiments:
  E9:  FL (FedAvg) trained without PortScan → detect PortScan at test time
  E10: FL (FedProx) trained without PortScan → detect PortScan at test time

Additional: also tests DoS Hulk as secondary holdout.

The research question:
  "Can a federated IDS detect a network attack it has NEVER seen?"

Zero-day detection metric:
  binary recall = fraction of ZD samples not predicted as BENIGN
  (any attack prediction counts as "detected")

Data leakage prevention:
  The unseen class is completely absent from all client training shards.
  Verified and documented in zero_day_meta.json.

Author: Federated-IDS Project – Gap 4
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

from evaluation.metrics import compute_metrics, save_metrics, plot_fl_rounds
from evaluation.client_metrics import compute_fairness_metrics, evaluate_all_clients, save_client_metrics
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights,
    make_mlp, set_weights, weight_bytes,
)
from zero_day.unseen_attack import create_zero_day_split, create_zeroday_client_splits
from zero_day.evaluation import evaluate_known, evaluate_zeroday, zero_day_report, print_zeroday_summary

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "gap4_zero_day"


def parse_args():
    p = argparse.ArgumentParser(description="Gap 4 – Zero-Day Attack Detection")
    p.add_argument("--n-rounds",     type=int,   default=10)
    p.add_argument("--local-epochs", type=int,   default=5)
    p.add_argument("--n-clients",    type=int,   default=5)
    p.add_argument("--holdout-classes", nargs="+", type=int, default=[10, 4],
                   help="Classes to hold out: 10=PortScan, 4=DoSHulk")
    p.add_argument("--mu",           type=float, default=0.01)
    p.add_argument("--random-state", type=int,   default=42)
    p.add_argument("--smoke",        action="store_true")
    return p.parse_args()


def run_zeroday_fl(
    client_data, client_names, X_test_known, y_test_known, X_test_zd, y_test_zd,
    known_class_names, class_names_full, sample_w_full, sample_w_known,
    n_rounds, local_epochs, run_dir, seed,
    use_fedprox=False, mu=0.01,
    unseen_class_name="Unknown",
) -> Dict:
    """Run FL on zero-day split and evaluate known + zero-day detection."""
    run_dir.mkdir(parents=True, exist_ok=True)
    n_clients = len(client_data)
    n_classes  = len(known_class_names)
    X_boot, y_boot = build_bootstrap(X_test_known, y_test_known, n_classes)

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models  = [copy.deepcopy(global_model) for _ in range(n_clients)]

    round_metrics = []
    best_f1 = -1.0
    t0 = time.perf_counter()

    for rnd in range(1, n_rounds + 1):
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        updated = []
        for cid in range(n_clients):
            X_c, y_c = client_data[cid]
            if len(X_c) == 0:
                continue
            m = client_models[cid]
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            sw    = np.concatenate([
                np.array([sample_w_known.get(int(yi), 1.0) for yi in y_c]),
                np.ones(len(y_boot))
            ])
            for _ in range(local_epochs):
                m.fit(X_aug, y_aug, sample_weight=sw)

            # FedProx proximal correction
            if use_fedprox and mu > 0:
                lw = get_weights(m)
                lw = [lw[i] - mu * (lw[i] - global_weights[i]) for i in range(len(lw))]
                set_weights(m, lw)

            w = get_weights(m)
            updated.append((w, len(X_c)))

        if not updated:
            break
        global_weights = fedavg_aggregate(updated)

        eval_m = copy.deepcopy(client_models[0])
        set_weights(eval_m, global_weights)

        y_pred = eval_m.predict(X_test_known)
        gm = compute_metrics(y_test_known, y_pred, known_class_names, label=f"Round {rnd}")

        # Zero-day probe each round
        zd = evaluate_zeroday(eval_m, X_test_zd, benign_label=0,
                              unseen_class_name=unseen_class_name)

        if gm["f1_macro"] > best_f1:
            best_f1 = gm["f1_macro"]
        print(f"  Rnd {rnd:2d}: F1={gm['f1_macro']:.4f} Acc={gm['accuracy']:.4f} "
              f"| ZD-recall={zd['zeroday_recall']:.4f}")

        round_metrics.append({
            "round":          rnd,
            "accuracy":       gm["accuracy"],
            "f1_macro":       gm["f1_macro"],
            "fpr_macro":      gm["fpr_macro"],
            "zeroday_recall": zd["zeroday_recall"],
        })

    total_time = time.perf_counter() - t0

    # Final evaluation
    set_weights(eval_m, global_weights)
    final_known = evaluate_known(eval_m, X_test_known, y_test_known, known_class_names)
    final_zd    = evaluate_zeroday(eval_m, X_test_zd, benign_label=0,
                                   unseen_class_name=unseen_class_name)
    print_zeroday_summary(final_known, final_zd)

    report = zero_day_report(
        final_known, final_zd,
        experiment_name=run_dir.name,
        save_path=str(run_dir / "zero_day_report.json"),
    )

    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    return {
        "known_accuracy": final_known["accuracy"],
        "known_f1_macro": final_known["f1_macro"],
        "zeroday_recall": final_zd["zeroday_recall"],
        "zeroday_miss_rate": final_zd["zeroday_miss_rate"],
        "n_zd_samples": final_zd["n_samples"],
        "total_fl_time_s": round(total_time, 2),
        "best_f1_macro": best_f1,
        "unseen_class_name": unseen_class_name,
    }


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds = 3
        args.holdout_classes = [10]
        print("  SMOKE TEST MODE")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")

    noniid_src = PROCESSED_DIR / "federated" / "research_noniid"
    all_results = {}

    print("=" * 65)
    print("  Gap 4 — Zero-Day Attack Detection Experiment")
    print("=" * 65)

    for unseen_cls in args.holdout_classes:
        cls_name = class_names[unseen_cls] if unseen_cls < len(class_names) else f"class_{unseen_cls}"
        print(f"\n{'─'*65}")
        print(f"  Held-out attack: {cls_name} (class {unseen_cls})")
        print(f"{'─'*65}")

        # Create zero-day split
        zd_out = PROCESSED_DIR / "federated" / f"zeroday_holdout_{unseen_cls}"
        split  = create_zero_day_split(
            X_train, y_train, X_test, y_test,
            unseen_cls, class_names, zd_out, args.random_state,
        )

        # Create per-client shards
        client_zd_dir = zd_out / "clients"
        client_data = create_zeroday_client_splits(
            split["X_train_known"], split["y_train_known"],
            noniid_src, unseen_cls, split["label_remap"], client_zd_dir,
            split["known_class_names"],
        )
        client_names = [f"client_{c}" for c in range(len(client_data))]

        # Build known-class sample weights (remapped)
        known_classes = split["known_classes"]
        sample_w_known = {new_lbl: float(cw[str(orig)])
                          for orig, new_lbl in split["label_remap"].items()
                          if str(orig) in cw}

        X_test_kn = split["X_test_known"]
        y_test_kn = split["y_test_known"]
        X_test_zd = split["X_test_zeroday"]
        y_test_zd = split["y_test_zeroday"]

        # E9: FedAvg
        print(f"\n  E9 — FedAvg (without {cls_name})")
        r_e9 = run_zeroday_fl(
            client_data, client_names, X_test_kn, y_test_kn,
            X_test_zd, y_test_zd,
            split["known_class_names"], class_names, sample_w, sample_w_known,
            args.n_rounds, args.local_epochs,
            run_dir=RESULTS_DIR / f"E9_FedAvg_holdout_{unseen_cls}",
            seed=args.random_state, use_fedprox=False, unseen_class_name=cls_name,
        )
        r_e9["experiment"] = f"E9_FedAvg_holdout_{cls_name}"
        all_results[f"E9_{cls_name}"] = r_e9

        # E10: FedProx
        print(f"\n  E10 — FedProx μ={args.mu} (without {cls_name})")
        r_e10 = run_zeroday_fl(
            client_data, client_names, X_test_kn, y_test_kn,
            X_test_zd, y_test_zd,
            split["known_class_names"], class_names, sample_w, sample_w_known,
            args.n_rounds, args.local_epochs,
            run_dir=RESULTS_DIR / f"E10_FedProx_holdout_{unseen_cls}",
            seed=args.random_state, use_fedprox=True, mu=args.mu, unseen_class_name=cls_name,
        )
        r_e10["experiment"] = f"E10_FedProx_holdout_{cls_name}"
        all_results[f"E10_{cls_name}"] = r_e10

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  GAP 4 — ZERO-DAY DETECTION SUMMARY")
    print("=" * 70)
    print(f"  {'Experiment':<35} {'Known F1':>9} {'ZD Recall':>10} {'ZD Miss':>9}")
    print("  " + "─" * 65)
    for name, r in all_results.items():
        print(f"  {name:<35} {r.get('known_f1_macro',0):>9.4f} "
              f"{r.get('zeroday_recall',0):>10.4f} {r.get('zeroday_miss_rate',0):>9.4f}")

    with open(RESULTS_DIR / "zero_day_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  Gap 4 COMPLETE ✅  →  {RESULTS_DIR}")


if __name__ == "__main__":
    main()
