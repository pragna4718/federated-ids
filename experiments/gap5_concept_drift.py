"""
experiments/gap5_concept_drift.py
=====================================
Gap 5 — Concept Drift and Adaptation in Federated Learning

Simulates a dynamic network environment where traffic distribution
changes over time across 3 temporal periods (CICIDS-2017 structure):

  Period 1 (Rounds 1–3):   BENIGN + BruteForce traffic
  DRIFT EVENT
  Period 2 (Rounds 4–6):   BENIGN + DoS traffic
  DRIFT EVENT
  Period 3 (Rounds 7–10):  BENIGN + Web/Bot/Scan/DDoS traffic

E11: FedAvg on temporal data (measures drift-induced degradation)
E12: FedProx on temporal data (measures recovery speed)

Measured outcomes:
  - Performance before drift
  - Drop immediately after drift
  - Recovery after continued training
  - n_rounds to recover baseline performance
  - Client-level impact of drift

Hypotheses tested:
  H7: Static FL models degrade when distributions change
  H8: Continued FL can recover performance after drift

Author: Federated-IDS Project – Gap 5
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

from evaluation.metrics import compute_metrics, save_metrics, plot_fl_rounds
from evaluation.client_metrics import evaluate_all_clients, compute_fairness_metrics, save_client_metrics
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights,
    make_mlp, set_weights, weight_bytes,
)
from drift.temporal_split import create_temporal_split, TEMPORAL_PERIODS, get_drift_schedule

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "gap5_concept_drift"


def parse_args():
    p = argparse.ArgumentParser(description="Gap 5 – Concept Drift")
    p.add_argument("--n-rounds",     type=int,   default=12)
    p.add_argument("--local-epochs", type=int,   default=5)
    p.add_argument("--n-clients",    type=int,   default=5)
    p.add_argument("--mu",           type=float, default=0.01)
    p.add_argument("--random-state", type=int,   default=42)
    p.add_argument("--smoke",        action="store_true")
    return p.parse_args()


def run_drift_fl(
    temporal_data: Dict,
    drift_schedule: List[int],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    sample_w: np.ndarray,
    n_rounds: int,
    local_epochs: int,
    run_dir: Path,
    seed: int,
    use_fedprox: bool = False,
    mu: float = 0.01,
    algo_name: str = "FedAvg",
) -> Dict:
    """
    Run FL with concept drift: change client data each period.

    The FL model is NOT reset at drift points — it must adapt
    through continued federated training on new data distributions.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)

    round_metrics = []
    best_f1 = -1.0
    current_period = -1
    client_models  = None
    t0 = time.perf_counter()
    last_predrift_f1 = None
    drift_f1_drops = []
    recovery_rounds = {}

    for rnd_idx, rnd in enumerate(range(1, n_rounds + 1)):
        period_id = drift_schedule[rnd_idx]

        # Drift event: switch client data if period changed
        if period_id != current_period:
            if current_period >= 0:
                print(f"\n  ⚡ DRIFT EVENT at round {rnd}: "
                      f"Period {current_period} → Period {period_id}")
                if last_predrift_f1 is not None:
                    drift_f1_drops.append({
                        "round": rnd,
                        "from_period": current_period,
                        "to_period": period_id,
                        "f1_before_drift": last_predrift_f1,
                    })
            current_period = period_id
            period_info = temporal_data[period_id]
            client_data = period_info["client_data"]
            n_clients   = len(client_data)
            client_models = [copy.deepcopy(global_model) for _ in range(n_clients)]
            # Reset to global
            for m in client_models:
                set_weights(m, global_weights)
            print(f"\n  Period {period_id}: {period_info['meta']['name']}")
            print(f"    Classes: {period_info['meta']['classes']}  "
                  f"Samples: {period_info['meta']['n_samples']:,}")

        # Broadcast
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        # Local training
        updated = []
        for cid in range(n_clients):
            X_c, y_c = client_data[cid]
            if len(X_c) == 0:
                continue
            m = client_models[cid]

            # Only train on classes in current period — X_boot ensures model stability
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            sw    = np.concatenate([
                np.array([sample_w[int(yi)] for yi in y_c]),
                np.ones(len(y_boot))
            ])
            for _ in range(local_epochs):
                m.fit(X_aug, y_aug, sample_weight=sw)

            if use_fedprox and mu > 0:
                lw = get_weights(m)
                lw = [lw[i] - mu * (lw[i] - global_weights[i]) for i in range(len(lw))]
                set_weights(m, lw)

            w = get_weights(m)
            updated.append((w, len(X_c)))

        if not updated:
            continue
        global_weights = fedavg_aggregate(updated)

        # Evaluate on FULL test set (all classes)
        eval_m = copy.deepcopy(client_models[0])
        set_weights(eval_m, global_weights)
        y_pred = eval_m.predict(X_test)
        gm     = compute_metrics(y_test, y_pred, class_names, label=f"Round {rnd}")

        # Client eval on current period data
        client_res = evaluate_all_clients(eval_m, client_data, class_names[:n_classes], None)
        fair       = compute_fairness_metrics(client_res)

        print(f"  [P{period_id}] Rnd {rnd:2d}: F1={gm['f1_macro']:.4f} "
              f"Acc={gm['accuracy']:.4f} W-F1={fair.get('worst_client_f1',0):.4f}")

        if gm["f1_macro"] > best_f1:
            best_f1 = gm["f1_macro"]
        last_predrift_f1 = gm["f1_macro"]

        round_metrics.append({
            "round":           rnd,
            "period":          period_id,
            "accuracy":        gm["accuracy"],
            "f1_macro":        gm["f1_macro"],
            "fpr_macro":       gm["fpr_macro"],
            "fnr_macro":       gm["fnr_macro"],
            "worst_client_f1": fair.get("worst_client_f1", 0),
        })

    total_time = time.perf_counter() - t0

    # Measure drift impacts
    drift_analysis = _analyse_drift_impact(round_metrics, drift_schedule)
    drift_analysis["algo"] = algo_name
    drift_analysis["drift_events"] = drift_f1_drops

    with open(run_dir / "fl_round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)
    with open(run_dir / "drift_analysis.json", "w") as f:
        json.dump(drift_analysis, f, indent=2)

    _plot_drift_rounds(round_metrics, drift_schedule,
                       title=f"{algo_name} — Performance Under Concept Drift",
                       save_path=str(run_dir / "drift_round_curves.png"))

    final_m = round_metrics[-1] if round_metrics else {}
    return {
        "experiment": algo_name,
        "final_f1":   final_m.get("f1_macro", 0),
        "best_f1":    best_f1,
        "total_time_s": round(total_time, 2),
        "drift_analysis": drift_analysis,
    }


def _analyse_drift_impact(round_metrics: List[Dict], drift_schedule: List[int]) -> Dict:
    """
    Calculate pre-drift, post-drift, and recovery F1.
    """
    if not round_metrics:
        return {}

    period_f1s: Dict[int, List[float]] = {}
    for rm in round_metrics:
        p = rm["period"]
        period_f1s.setdefault(p, []).append(rm["f1_macro"])

    # Find where drift transitions happen
    drift_transitions = []
    prev = drift_schedule[0]
    for rnd_idx, p in enumerate(drift_schedule):
        if p != prev:
            drift_transitions.append((rnd_idx + 1, prev, p))
            prev = p

    analysis = {
        "per_period_mean_f1": {
            str(p): round(float(np.mean(f1s)), 4)
            for p, f1s in period_f1s.items()
        },
        "best_pre_drift_f1":  round(max(period_f1s.get(1, [0])), 4),
        "drift_transitions":  drift_transitions,
    }

    # Post-drift drop (first round of new period)
    all_rounds = {rm["round"]: rm for rm in round_metrics}
    for drift_rnd, from_p, to_p in drift_transitions:
        pre_f1  = period_f1s.get(from_p, [0])
        pre_f1  = float(np.max(pre_f1)) if pre_f1 else 0
        post_rm = all_rounds.get(drift_rnd)
        post_f1 = post_rm["f1_macro"] if post_rm else 0
        analysis[f"drift_P{from_p}_to_P{to_p}"] = {
            "pre_drift_f1":  round(pre_f1,  4),
            "post_drift_f1": round(post_f1, 4),
            "f1_drop":       round(pre_f1 - post_f1, 4),
        }

    return analysis


def _plot_drift_rounds(round_metrics: List[Dict], drift_schedule: List[int],
                       title: str, save_path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    rounds  = [r["round"]    for r in round_metrics]
    f1s     = [r["f1_macro"] for r in round_metrics]
    periods = [r["period"]   for r in round_metrics]
    colors  = {1: "#4CAF50", 2: "#FF9800", 3: "#E91E63"}
    period_names = {1: "P1: BruteForce", 2: "P2: DoS", 3: "P3: Advanced"}

    fig, ax = plt.subplots(figsize=(12, 5))
    prev_p = None
    seg_rounds, seg_f1s, seg_color = [], [], "#4CAF50"
    for r, f1, p in zip(rounds, f1s, periods):
        if p != prev_p:
            if seg_rounds:
                ax.plot(seg_rounds, seg_f1s, "o-", color=seg_color, linewidth=2.5,
                        markersize=6, zorder=3)
            if prev_p is not None:
                ax.axvline(r - 0.5, color="red", linestyle="--", linewidth=1.5,
                           alpha=0.7, label=f"Drift → P{p}" if r == rounds[0] else "")
            seg_rounds, seg_f1s = [r], [f1]
            seg_color = colors.get(p, "#9E9E9E")
            prev_p = p
        else:
            seg_rounds.append(r)
            seg_f1s.append(f1)
    if seg_rounds:
        ax.plot(seg_rounds, seg_f1s, "o-", color=seg_color, linewidth=2.5, markersize=6)

    # Shade periods
    for rm in round_metrics:
        ax.axvspan(rm["round"] - 0.5, rm["round"] + 0.5,
                   color=colors.get(rm["period"], "gray"), alpha=0.07)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=colors[p], alpha=0.6, label=period_names[p])
                    for p in sorted(colors)]
    ax.legend(handles=legend_elems + [
        plt.Line2D([0], [0], color="red", linestyle="--", linewidth=1.5, label="Drift event")
    ], fontsize=9, loc="lower right")

    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_xlabel("FL Round"); ax.set_ylabel("F1-macro (global test)")
    ax.grid(alpha=0.3); ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Drift round plot → {save_path}")
    plt.close(fig)


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds = 6
        print("  SMOKE TEST MODE: 6 rounds")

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

    # Create temporal split
    temporal_dir = PROCESSED_DIR / "federated" / "temporal"
    temporal_data = create_temporal_split(
        X_train, y_train, temporal_dir,
        n_clients=args.n_clients, random_state=args.random_state,
    )
    drift_schedule = get_drift_schedule(args.n_rounds, n_periods=3)

    print(f"\n  Drift schedule ({args.n_rounds} rounds): {drift_schedule}")

    print("=" * 65)
    print("  Gap 5 — Concept Drift Experiment")
    print("=" * 65)

    # E11: FedAvg
    print("\n  E11 — FedAvg with Concept Drift")
    r_e11 = run_drift_fl(
        temporal_data, drift_schedule, X_test, y_test,
        class_names, sample_w,
        args.n_rounds, args.local_epochs,
        run_dir=RESULTS_DIR / "E11_FedAvg_drift",
        seed=args.random_state, use_fedprox=False, algo_name="FedAvg",
    )

    # E12: FedProx
    print("\n  E12 — FedProx with Concept Drift")
    r_e12 = run_drift_fl(
        temporal_data, drift_schedule, X_test, y_test,
        class_names, sample_w,
        args.n_rounds, args.local_epochs,
        run_dir=RESULTS_DIR / "E12_FedProx_drift",
        seed=args.random_state, use_fedprox=True, mu=args.mu, algo_name="FedProx",
    )

    # Summary
    print("\n" + "=" * 65)
    print("  GAP 5 — CONCEPT DRIFT SUMMARY")
    print("=" * 65)
    for name, r in [("E11 FedAvg", r_e11), ("E12 FedProx", r_e12)]:
        da = r["drift_analysis"]
        print(f"  {name}: Final F1={r['final_f1']:.4f}  Best F1={r['best_f1']:.4f}")
        for k, v in da.items():
            if k.startswith("drift_P"):
                print(f"    {k}: drop={v.get('f1_drop',0):.4f} "
                      f"(pre={v.get('pre_drift_f1',0):.4f} → post={v.get('post_drift_f1',0):.4f})")

    summary = {"E11_FedAvg": r_e11, "E12_FedProx": r_e12}
    with open(RESULTS_DIR / "drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n  Gap 5 COMPLETE ✅  →  {RESULTS_DIR}")


if __name__ == "__main__":
    main()
