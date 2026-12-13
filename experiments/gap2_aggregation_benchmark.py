"""
experiments/gap2_aggregation_benchmark.py
=========================================
Comprehensive Byzantine-Robust Aggregation, DP-Robustness-Fairness, and
Computational/Communication Cost Benchmark for Federated-IDS.

Addresses IEEE Reviewer Feedback:
  - Compares FedAvg, FedProx, Coordinate-wise Median, and Trimmed Mean across
    Clean, Gradient Scaling (alpha=10.0), and Sign Flip poisoning attacks.
  - Sweeps malicious client participation (0%, 20%, 40%).
  - Evaluates interaction of update-level Gaussian DP noise (sigma in
    {0.0, 0.01, 0.1, 0.5}) with Byzantine defenses on accuracy, macro F1,
    client fairness (Jain's index & worst-client F1), and robustness.
  - Instruments per-client training time, server aggregation time, and
    simulated in-memory parameter exchange size (explicitly distinguished from
    physical network latency/bandwidth).

Outputs:
  results/gap2_aggregation_benchmark/aggregation_benchmark.json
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

from evaluation.client_metrics import compute_fairness_metrics, evaluate_all_clients
from evaluation.metrics import compute_metrics
from experiments.fl_engine import (
    apply_proximal_correction,
    build_bootstrap,
    fedavg_aggregate,
    get_weights,
    make_mlp,
    set_weights,
    weight_bytes,
)
from privacy.differential_privacy import DP_CLIP_NORM_DEFAULT, dp_privatise_update
from security.defenses import coordinate_median_aggregate, trimmed_mean_aggregate
from security.poisoning import GradientScalingAttack, SignFlipAttack, select_malicious_clients

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "gap2_aggregation_benchmark"


def parse_args():
    p = argparse.ArgumentParser(description="Byzantine Aggregation + DP + Cost Benchmark")
    p.add_argument("--n-rounds", type=int, default=8)
    p.add_argument("--local-epochs", type=int, default=4)
    p.add_argument("--n-clients", type=int, default=5)
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--scale-factor", type=float, default=10.0)
    p.add_argument("--trim-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def load_noniid_clients(n_clients: int) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[str]]:
    data_dir = PROCESSED_DIR / "federated" / "research_noniid"
    client_data, client_names = [], []
    for cid in range(n_clients):
        cdir = data_dir / f"client_{cid}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        meta_p = cdir / "metadata.json"
        meta = json.load(open(meta_p)) if meta_p.exists() else {}
        client_data.append((X, y))
        client_names.append(meta.get("name", f"client_{cid}"))
    return client_data, client_names


def _aggregate(
    strategy: str,
    updates: List[Tuple[List[np.ndarray], int]],
    trim_fraction: float = 0.2,
) -> List[np.ndarray]:
    if strategy in ("fedavg", "fedprox"):
        return fedavg_aggregate(updates)
    if strategy == "coordinate_median":
        return coordinate_median_aggregate(updates)
    if strategy == "trimmed_mean":
        return trimmed_mean_aggregate(updates, trim_fraction=trim_fraction)
    raise ValueError(f"Unknown strategy: {strategy}")


def run_benchmark_trial(
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    client_names: List[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    sample_w: np.ndarray,
    strategy: str,
    attack_name: str,
    malicious_frac: float,
    dp_sigma: float,
    n_rounds: int,
    local_epochs: int,
    mu: float,
    scale_factor: float,
    trim_fraction: float,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    n_clients = len(client_data)
    n_classes = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    if attack_name == "clean" or malicious_frac <= 0.0:
        malicious_ids: List[int] = []
        attack = None
    else:
        n_mal = max(1, int(round(n_clients * malicious_frac)))
        malicious_ids = sorted(rng.choice(n_clients, size=min(n_mal, n_clients), replace=False).tolist())
        if attack_name == "gradient_scaling":
            attack = GradientScalingAttack(scale_factor=scale_factor)
        elif attack_name == "sign_flip":
            attack = SignFlipAttack()
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

    malicious_set = set(malicious_ids)

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models = [copy.deepcopy(global_model) for _ in range(n_clients)]

    model_update_bytes = weight_bytes(global_weights)
    total_comm_bytes = 0
    client_train_times: List[float] = []
    agg_times: List[float] = []
    round_history: List[Dict] = []

    t_start = time.perf_counter()
    eval_m = copy.deepcopy(client_models[0])

    for rnd in range(1, n_rounds + 1):
        comm_down = model_update_bytes * n_clients
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        updates = []
        comm_up = 0
        rnd_client_times = []

        for cid in range(n_clients):
            t_c0 = time.perf_counter()
            X_c, y_c = client_data[cid]
            m = client_models[cid]
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            sw = np.concatenate([
                np.array([sample_w[int(yi)] for yi in y_c]),
                np.ones(len(y_boot)),
            ])
            for _ in range(local_epochs):
                m.fit(X_aug, y_aug, sample_weight=sw)

            if strategy == "fedprox":
                apply_proximal_correction(m, global_weights, mu=mu)

            w = get_weights(m)
            rnd_client_times.append(time.perf_counter() - t_c0)

            if cid in malicious_set and attack is not None:
                w = attack.poison(w, global_weights)

            if dp_sigma > 0.0:
                w = dp_privatise_update(w, DP_CLIP_NORM_DEFAULT, dp_sigma, rng)

            updates.append((w, len(X_c)))
            comm_up += weight_bytes(w)

        client_train_times.extend(rnd_client_times)
        total_comm_bytes += comm_down + comm_up

        t_agg0 = time.perf_counter()
        global_weights = _aggregate(strategy, updates, trim_fraction=trim_fraction)
        agg_time_s = time.perf_counter() - t_agg0
        agg_times.append(agg_time_s)

        set_weights(eval_m, global_weights)
        y_pred = eval_m.predict(X_test)
        gm = compute_metrics(y_test, y_pred, class_names, label=f"{strategy}_{attack_name}_r{rnd}")
        round_history.append({
            "round": rnd,
            "accuracy": gm["accuracy"],
            "f1_macro": gm["f1_macro"],
            "fpr_macro": gm["fpr_macro"],
            "fnr_macro": gm["fnr_macro"],
            "comm_bytes_round": comm_down + comm_up,
            "client_train_time_mean_s": round(float(np.mean(rnd_client_times)), 4),
            "aggregation_time_s": round(float(agg_time_s), 6),
        })

    total_time_s = time.perf_counter() - t_start

    set_weights(eval_m, global_weights)
    y_pred_final = eval_m.predict(X_test)
    fm = compute_metrics(y_test, y_pred_final, class_names, label=f"{strategy}_{attack_name}_final")
    fc = evaluate_all_clients(eval_m, client_data, class_names, client_names)
    ff = compute_fairness_metrics(fc)

    return {
        "strategy": strategy,
        "attack": attack_name,
        "malicious_frac": round(malicious_frac, 2) if attack_name != "clean" else 0.0,
        "n_malicious": len(malicious_ids),
        "malicious_ids": malicious_ids,
        "dp_sigma": dp_sigma,
        "dp_note": "Update-level L2 clip + Gaussian noise (no formal epsilon-delta accounting)" if dp_sigma > 0 else "No DP",
        "accuracy": fm["accuracy"],
        "precision_macro": fm["precision_macro"],
        "recall_macro": fm["recall_macro"],
        "f1_macro": fm["f1_macro"],
        "f1_weighted": fm["f1_weighted"],
        "fpr_macro": fm["fpr_macro"],
        "fnr_macro": fm["fnr_macro"],
        "worst_client_f1": ff.get("worst_client_f1", 0.0),
        "mean_client_f1": ff.get("mean_f1", 0.0),
        "jain_fairness_index": ff.get("jain_fairness_index", 0.0),
        "performance_gap": ff.get("performance_gap", 0.0),
        "client_f1s": {r["client_name"]: r["f1_macro"] for r in fc},
        "total_fl_time_s": round(total_time_s, 3),
        "mean_client_train_time_s": round(float(np.mean(client_train_times)), 4),
        "mean_aggregation_time_s": round(float(np.mean(agg_times)), 6),
        "model_update_bytes": model_update_bytes,
        "total_comm_bytes": total_comm_bytes,
        "total_comm_mb": round(total_comm_bytes / 1e6, 3),
        "comm_mode": "simulated_in_memory",
        "participation_rate": 1.0,
        "n_rounds": n_rounds,
        "round_history": round_history,
    }


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds = 3
        args.local_epochs = 2

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    sample_w = np.array([cw[str(i)] for i in range(len(class_names))], dtype=np.float64)
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    client_data, client_names = load_noniid_clients(args.n_clients)

    strategies = ["fedavg", "fedprox", "coordinate_median", "trimmed_mean"]
    attacks = ["clean", "gradient_scaling", "sign_flip"]

    print("=" * 70)
    print("  Gap 2 Extended Benchmark — Byzantine Aggregation, DP & Cost")
    print("=" * 70)

    # 1. Strategy x Attack matrix (20% malicious for attacks)
    agg_vs_attack = []
    for strat in strategies:
        for atk in attacks:
            m_frac = 0.0 if atk == "clean" else 0.2
            print(f"  [Matrix] strategy={strat:<18} attack={atk:<16} mal={m_frac:.0%}")
            res = run_benchmark_trial(
                client_data, client_names, X_test, y_test, class_names, sample_w,
                strategy=strat, attack_name=atk, malicious_frac=m_frac, dp_sigma=0.0,
                n_rounds=args.n_rounds, local_epochs=args.local_epochs,
                mu=args.mu, scale_factor=args.scale_factor,
                trim_fraction=args.trim_fraction, seed=args.seed,
            )
            agg_vs_attack.append(res)

    # 2. Malicious participation sweep (0%, 20%, 40%) under Gradient Scaling & Sign Flip
    malicious_sweep = []
    for atk in ["gradient_scaling", "sign_flip"]:
        for m_frac in [0.0, 0.2, 0.4]:
            for strat in strategies:
                if m_frac == 0.0:
                    # Reuse clean result from agg_vs_attack
                    existing = next(
                        (r for r in agg_vs_attack if r["strategy"] == strat and r["attack"] == "clean"),
                        None,
                    )
                    if existing:
                        copy_r = copy.deepcopy(existing)
                        copy_r["attack_context"] = atk
                        copy_r["malicious_frac"] = 0.0
                        malicious_sweep.append(copy_r)
                        continue
                print(f"  [Sweep]  attack={atk:<16} mal={m_frac:.0%} strategy={strat:<18}")
                res = run_benchmark_trial(
                    client_data, client_names, X_test, y_test, class_names, sample_w,
                    strategy=strat, attack_name=atk, malicious_frac=m_frac, dp_sigma=0.0,
                    n_rounds=args.n_rounds, local_epochs=args.local_epochs,
                    mu=args.mu, scale_factor=args.scale_factor,
                    trim_fraction=args.trim_fraction, seed=args.seed,
                )
                res["attack_context"] = atk
                malicious_sweep.append(res)

    # 3. DP x Robustness x Fairness interaction
    dp_sigmas = [0.0, 0.01, 0.1, 0.5] if not args.smoke else [0.0, 0.01, 0.1]
    dp_configs = [
        ("FedAvg (Clean)", "fedavg", "clean", 0.0),
        ("FedAvg (GradScale 20%)", "fedavg", "gradient_scaling", 0.2),
        ("Coord-Median (GradScale 20%)", "coordinate_median", "gradient_scaling", 0.2),
        ("Trimmed-Mean (GradScale 20%)", "trimmed_mean", "gradient_scaling", 0.2),
    ]
    dp_robustness = []
    for label, strat, atk, m_frac in dp_configs:
        for sigma in dp_sigmas:
            print(f"  [DP]     {label:<28} sigma={sigma}")
            res = run_benchmark_trial(
                client_data, client_names, X_test, y_test, class_names, sample_w,
                strategy=strat, attack_name=atk, malicious_frac=m_frac, dp_sigma=sigma,
                n_rounds=args.n_rounds, local_epochs=args.local_epochs,
                mu=args.mu, scale_factor=args.scale_factor,
                trim_fraction=args.trim_fraction, seed=args.seed,
            )
            res["config_label"] = label
            dp_robustness.append(res)

    payload = {
        "metadata": {
            "n_rounds": args.n_rounds,
            "local_epochs": args.local_epochs,
            "n_clients": args.n_clients,
            "mu": args.mu,
            "scale_factor": args.scale_factor,
            "trim_fraction": args.trim_fraction,
            "seed": args.seed,
            "comm_mode": "simulated_in_memory",
            "dp_disclaimer": (
                "Update-level L2 clipping (C=1.0) + Gaussian noise N(0, (sigma*C)^2); "
                "no formal (epsilon, delta) privacy budget accounting is computed."
            ),
        },
        "aggregation_vs_attack": agg_vs_attack,
        "malicious_sweep": malicious_sweep,
        "dp_robustness_fairness": dp_robustness,
    }

    out_path = RESULTS_DIR / "aggregation_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n  Benchmark COMPLETE -> {out_path}")


if __name__ == "__main__":
    main()
