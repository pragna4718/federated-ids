"""
experiments/gap2_privacy_security.py
=======================================
Gap 2 — Privacy + Security + Heterogeneous FL Integration

Runs 5 integrated experiments on Non-IID clients:

  E1: FedAvg + Non-IID (clean baseline — loaded from Phase 9)
  E6: FedAvg + Non-IID + Differential Privacy (σ sweep)
  E7: FedAvg + Non-IID + Malicious Client (gradient scaling)
  E8: FedAvg + Non-IID + DP + Malicious Client + Robust Aggregation

Research hypotheses tested:
  H3: DP introduces measurable privacy-utility tradeoff
  H4: Malicious clients degrade FedAvg; robust aggregation reduces it

Each experiment includes:
  Global metrics (accuracy, F1, FPR, FNR)
  Client-level metrics (per-client F1, fairness)
  Communication cost

Author: Federated-IDS Project – Gap 2
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_metrics, save_metrics, print_metrics_summary
from evaluation.client_metrics import (
    compute_fairness_metrics, evaluate_all_clients,
    plot_client_f1_bar, save_client_metrics,
)
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights,
    make_mlp, set_weights, weight_bytes,
)
from privacy.differential_privacy import (
    dp_privatise_update, dp_config_summary, DP_NOISE_LEVELS, DP_CLIP_NORM_DEFAULT,
)
from security.poisoning import GradientScalingAttack, select_malicious_clients
from security.defenses import get_aggregator

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "gap2_privacy_security"


def parse_args():
    p = argparse.ArgumentParser(description="Gap 2 – Privacy + Security")
    p.add_argument("--n-rounds",         type=int,   default=10)
    p.add_argument("--local-epochs",     type=int,   default=5)
    p.add_argument("--n-clients",        type=int,   default=5)
    p.add_argument("--malicious-frac",   type=float, default=0.2)
    p.add_argument("--scale-factor",     type=float, default=10.0)
    p.add_argument("--dp-sigma-sweep",   nargs="+",  type=float, default=[0.0, 0.01, 0.1, 0.5])
    p.add_argument("--random-state",     type=int,   default=42)
    p.add_argument("--smoke",            action="store_true")
    return p.parse_args()


def load_noniid_clients(n_clients: int) -> Tuple[List, List[str]]:
    data_dir = PROCESSED_DIR / "federated" / "research_noniid"
    client_data, client_names = [], []
    for cid in range(n_clients):
        cdir = data_dir / f"client_{cid}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        meta = json.load(open(cdir / "metadata.json")) if (cdir / "metadata.json").exists() else {}
        client_data.append((X, y))
        client_names.append(meta.get("name", f"client_{cid}"))
    return client_data, client_names


def run_fl(
    client_data, client_names, X_test, y_test, class_names, sample_w,
    n_rounds, local_epochs, run_dir, seed,
    dp_sigma=0.0, clip_norm=1.0,
    malicious_ids=None, attack=None,
    aggregator_fn=None,
) -> Dict:
    """
    Single FL simulation supporting DP, poisoning, and robust aggregation.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_clients = len(client_data)
    n_classes  = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    if aggregator_fn is None:
        aggregator_fn = fedavg_aggregate

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models  = [copy.deepcopy(global_model) for _ in range(n_clients)]

    malicious = set(malicious_ids or [])
    round_metrics = []
    best_f1 = -1.0
    total_comm = 0
    t0 = time.perf_counter()

    for rnd in range(1, n_rounds + 1):
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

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

            # Poisoning attack (malicious clients)
            if cid in malicious and attack is not None:
                w = attack.poison(w, global_weights)

            # DP noise
            if dp_sigma > 0:
                w = dp_privatise_update(w, clip_norm, dp_sigma, rng)

            updated.append((w, len(X_c)))
            total_comm += weight_bytes(w) * 2

        global_weights = aggregator_fn(updated)

        eval_m = copy.deepcopy(client_models[0])
        set_weights(eval_m, global_weights)
        y_pred = eval_m.predict(X_test)
        gm = compute_metrics(y_test, y_pred, class_names, label=f"Round {rnd}")
        gm["round"] = rnd
        if gm["f1_macro"] > best_f1:
            best_f1 = gm["f1_macro"]

        # Client eval
        client_results = evaluate_all_clients(eval_m, client_data, class_names, client_names)
        fairness = compute_fairness_metrics(client_results)

        print(f"    Rnd {rnd:2d}: F1={gm['f1_macro']:.4f} Acc={gm['accuracy']:.4f} "
              f"W-F1={fairness.get('worst_client_f1',0):.4f}")
        round_metrics.append({
            "round":            rnd,
            "accuracy":         gm["accuracy"],
            "f1_macro":         gm["f1_macro"],
            "fpr_macro":        gm["fpr_macro"],
            "fnr_macro":        gm["fnr_macro"],
            "worst_client_f1":  fairness.get("worst_client_f1", 0),
            "jain_index":       fairness.get("jain_fairness_index", 0),
        })

    total_time = time.perf_counter() - t0

    # Final evaluation
    set_weights(eval_m, global_weights)
    y_pred_f = eval_m.predict(X_test)
    fm = compute_metrics(y_test, y_pred_f, class_names, label="Final")
    fc = evaluate_all_clients(eval_m, client_data, class_names, client_names)
    ff = compute_fairness_metrics(fc)

    fm.update({
        "total_fl_time_s": round(total_time, 2),
        "total_comm_bytes": total_comm,
        "best_f1_macro": best_f1,
        "dp_sigma": dp_sigma,
        "malicious_clients": sorted(malicious),
        "n_malicious": len(malicious),
    })
    save_metrics(fm, str(run_dir / "fl_final_metrics.json"))
    save_client_metrics(fc, ff, str(run_dir / "client_metrics.json"))
    plot_client_f1_bar(fc, title=f"Client F1 – {run_dir.name}",
                       save_path=str(run_dir / "client_f1_bar.png"))
    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    return {
        "accuracy":         fm["accuracy"],
        "f1_macro":         fm["f1_macro"],
        "f1_weighted":      fm["f1_weighted"],
        "fpr_macro":        fm["fpr_macro"],
        "fnr_macro":        fm["fnr_macro"],
        "worst_client_f1":  ff.get("worst_client_f1", 0),
        "jain_index":       ff.get("jain_fairness_index", 0),
        "total_fl_time_s":  round(total_time, 2),
        "total_comm_mb":    round(total_comm / 1e6, 2),
        "best_f1_macro":    best_f1,
        "dp_sigma":         dp_sigma,
        "n_malicious":      len(malicious),
    }


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds = 3
        args.dp_sigma_sweep = [0.0, 0.1]
        print("  SMOKE TEST MODE")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    client_data, client_names = load_noniid_clients(args.n_clients)
    malicious_ids = select_malicious_clients(args.n_clients, args.malicious_frac,
                                             args.random_state)
    attack = GradientScalingAttack(scale_factor=args.scale_factor)
    print(f"\n  Malicious clients: {malicious_ids}")
    print(f"  DP sigma sweep: {args.dp_sigma_sweep}")

    comparison = {}

    # E1: Load existing Phase 9 results (clean FedAvg baseline)
    e1_path = ROOT / "results" / "federated" / "research_noniid" / "fl_final_metrics.json"
    if e1_path.exists():
        e1_m = json.load(open(e1_path))
        comparison["E1_FedAvg_NonIID_Clean"] = {
            "accuracy": e1_m.get("accuracy"), "f1_macro": e1_m.get("f1_macro"),
            "fpr_macro": e1_m.get("fpr_macro"), "fnr_macro": e1_m.get("fnr_macro"),
            "dp_sigma": 0.0, "n_malicious": 0, "source": "Phase 9",
        }
        print(f"\n  E1 (clean baseline) loaded: F1={e1_m.get('f1_macro'):.4f}")
    else:
        print("  ⚠️  E1 baseline not found — will run fresh")

    # E6: DP sweep
    print("\n" + "="*65)
    print("  E6 — FedAvg + Non-IID + Differential Privacy")
    print("="*65)
    dp_results = {}
    for sigma in args.dp_sigma_sweep:
        label = f"E6_DP_sigma{sigma}"
        print(f"\n  σ = {sigma}")
        r = run_fl(
            client_data, client_names, X_test, y_test, class_names, sample_w,
            args.n_rounds, args.local_epochs,
            run_dir=RESULTS_DIR / f"E6_dp_sigma{sigma}",
            seed=args.random_state, dp_sigma=sigma, clip_norm=DP_CLIP_NORM_DEFAULT,
        )
        r["experiment"] = label
        dp_results[sigma] = r
        comparison[label] = r

    # E7: Malicious client attack
    print("\n" + "="*65)
    print(f"  E7 — FedAvg + Non-IID + Malicious ({malicious_ids})")
    print("="*65)
    r_e7 = run_fl(
        client_data, client_names, X_test, y_test, class_names, sample_w,
        args.n_rounds, args.local_epochs,
        run_dir=RESULTS_DIR / "E7_poisoning",
        seed=args.random_state, dp_sigma=0.0,
        malicious_ids=malicious_ids, attack=attack,
        aggregator_fn=fedavg_aggregate,
    )
    r_e7["experiment"] = "E7_FedAvg_Poison"
    comparison["E7_FedAvg_Poison"] = r_e7

    # E8: DP + Poison + Robust Aggregation
    print("\n" + "="*65)
    print("  E8 — FedAvg + Non-IID + DP + Malicious + Coord-Median Defense")
    print("="*65)
    robust_agg = get_aggregator("coordinate_median")
    r_e8 = run_fl(
        client_data, client_names, X_test, y_test, class_names, sample_w,
        args.n_rounds, args.local_epochs,
        run_dir=RESULTS_DIR / "E8_dp_poison_defense",
        seed=args.random_state, dp_sigma=0.01, clip_norm=DP_CLIP_NORM_DEFAULT,
        malicious_ids=malicious_ids, attack=attack,
        aggregator_fn=robust_agg,
    )
    r_e8["experiment"] = "E8_DP_Poison_Median"
    comparison["E8_DP_Poison_Median"] = r_e8

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  GAP 2 — PRIVACY + SECURITY COMPARISON")
    print("=" * 75)
    hdr = f"  {'Experiment':<35} {'F1-M':>7} {'Acc':>7} {'FPR':>7} {'W-F1':>7} {'σ':>6} {'Mal':>4}"
    print(hdr); print("  " + "─" * 72)
    for name, vals in comparison.items():
        print(f"  {name:<35} {vals.get('f1_macro',0):>7.4f} {vals.get('accuracy',0):>7.4f} "
              f"{vals.get('fpr_macro',0):>7.4f} {vals.get('worst_client_f1',0) or 0:>7.4f} "
              f"{vals.get('dp_sigma',0):>6.3f} {vals.get('n_malicious',0):>4}")

    with open(RESULTS_DIR / "privacy_security_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    _plot_privacy_security(comparison, dp_results, RESULTS_DIR)

    print(f"\n  Gap 2 COMPLETE ✅  →  {RESULTS_DIR}")


def _plot_privacy_security(comparison: Dict, dp_results: Dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Gap 2 — Privacy + Security Experiment", fontsize=14, fontweight="bold")

    # DP tradeoff curve
    sigmas = sorted(dp_results.keys())
    f1s    = [dp_results[s]["f1_macro"]   for s in sigmas]
    fprs   = [dp_results[s]["fpr_macro"]  for s in sigmas]
    axes[0].plot(sigmas, f1s, "o-", color="#2196F3", linewidth=2, markersize=7)
    axes[0].set_title("DP: σ vs F1-macro", fontweight="bold")
    axes[0].set_xlabel("Noise σ"); axes[0].set_ylabel("F1-macro")
    axes[0].grid(alpha=0.3)

    # E1 vs E7 vs E8 bar
    keys   = [k for k in ["E1_FedAvg_NonIID_Clean", "E7_FedAvg_Poison", "E8_DP_Poison_Median"]
              if k in comparison]
    labels = ["E1: Clean", "E7: Poisoned", "E8: DP+Defense"][:len(keys)]
    vals   = [comparison[k]["f1_macro"] or 0 for k in keys]
    colors = ["#4CAF50", "#F44336", "#2196F3"]
    axes[1].bar(range(len(labels)), vals, color=colors[:len(labels)], alpha=0.85)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    axes[1].set_title("Security: Attack vs Defense", fontweight="bold")
    axes[1].set_ylabel("F1-macro"); axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    # Worst-client F1 comparison
    wkeys  = list(comparison.keys())
    wvals  = [comparison[k].get("worst_client_f1") or 0 for k in wkeys]
    axes[2].bar(range(len(wkeys)), wvals, color="#FF9800", alpha=0.85)
    axes[2].set_xticks(range(len(wkeys)))
    axes[2].set_xticklabels([k.replace("_", "\n")[:20] for k in wkeys], fontsize=7, rotation=30)
    axes[2].set_title("Worst-Client F1", fontweight="bold")
    axes[2].set_ylabel("Worst F1"); axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "privacy_security_comparison.png", dpi=150, bbox_inches="tight")
    print(f"  Privacy+Security plot → {out_dir / 'privacy_security_comparison.png'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
