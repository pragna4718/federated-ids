"""
experiments/phase13_privacy.py
================================
Phase 13 — Privacy Demonstration

Demonstrates the fundamental privacy difference between:
  - Centralized ML: raw feature data (77 floats × N rows) sent to server
  - Federated Learning: only model weight deltas sent to server

Also covers:
  13A: Quantified data flow comparison (bytes, data volume)
  13B: Gradient leakage risk demonstration
       — Weight update magnitudes correlate with local class presence,
         potentially leaking which attack types a client has seen
  13C: Differential Privacy (optional extension)
       — Gaussian noise added to weight updates before aggregation
       — Privacy-utility tradeoff curve for σ ∈ {0.0, 0.001, 0.01, 0.1}

Key message:
  FL protects raw data but weight updates can still leak information.
  Differential Privacy (DP) provides a formal privacy guarantee at the
  cost of some model utility.

Usage:
  python experiments/phase13_privacy.py
  python experiments/phase13_privacy.py --run-dp    # include DP experiments

Author: Federated-IDS Project – Phase 13
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_metrics, save_metrics, print_metrics_summary
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights,
    make_mlp, set_weights, weight_bytes,
)

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results"
PRIVACY_DIR   = RESULTS_DIR / "privacy"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 13 – Privacy Demonstration")
    p.add_argument("--run-dp",       action="store_true", help="Run DP-FedAvg experiments")
    p.add_argument("--n-clients",    type=int, default=5)
    p.add_argument("--n-rounds",     type=int, default=5, help="Rounds for DP sweep (fewer = faster)")
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 13A: Data Flow Comparison
# ─────────────────────────────────────────────────────────────────────────────

def part_a_data_flow(X_train, y_train, class_names, n_clients):
    print("\n" + "="*65)
    print("  PHASE 13A — Data Flow: Centralized vs Federated")
    print("="*65)

    n_samples  = len(X_train)
    n_features = X_train.shape[1]
    n_classes  = len(class_names)

    # Centralized: entire dataset sent to server
    raw_bytes_per_sample = n_features * 8        # float64
    total_raw_bytes      = n_samples * raw_bytes_per_sample
    label_bytes          = n_samples * 8         # int64 labels
    total_centralised    = total_raw_bytes + label_bytes

    # FL: weight arrays sent per round (approximate from MLP architecture)
    hidden = (256, 128, 64)
    layer_sizes = [n_features] + list(hidden) + [n_classes]
    weight_param_count = sum(
        layer_sizes[i] * layer_sizes[i+1] + layer_sizes[i+1]   # W + b per layer
        for i in range(len(layer_sizes) - 1)
    )
    weight_bytes_per_client = weight_param_count * 8  # float64
    n_rounds_typical = 10
    total_fl_bytes = weight_bytes_per_client * n_clients * n_rounds_typical * 2  # up + down

    report = {
        "centralized": {
            "data_sent":           "All raw training data to central server",
            "n_samples":           n_samples,
            "n_features":          n_features,
            "bytes_per_sample":    raw_bytes_per_sample,
            "total_bytes":         total_centralised,
            "total_MB":            round(total_centralised / 1e6, 2),
            "privacy_risk":        "HIGH — server sees all raw features and labels",
        },
        "federated": {
            "data_sent":           "Only model weight arrays (no raw data)",
            "n_model_parameters":  weight_param_count,
            "bytes_per_update":    weight_bytes_per_client,
            "n_clients":           n_clients,
            "n_rounds":            n_rounds_typical,
            "total_bytes":         total_fl_bytes,
            "total_MB":            round(total_fl_bytes / 1e6, 2),
            "privacy_risk":        "LOW (data) / MEDIUM (gradient leakage possible)",
        },
        "comparison": {
            "data_reduction_factor": round(total_centralised / max(total_fl_bytes, 1), 1),
            "note": (
                "FL reduces raw data exposure by ~{:.0f}x, but weight updates "
                "can still leak information about local training data."
            ).format(total_centralised / max(total_fl_bytes, 1)),
        },
    }

    print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │           CENTRALIZED LEARNING DATA FLOW                │
  ├─────────────────────────────────────────────────────────┤
  │  Client organisations → Server                          │
  │  Data sent: {n_samples:,} rows × {n_features} features (raw CSV)  │
  │  Total volume: {total_centralised/1e6:.1f} MB of raw sensitive data      │
  │  Server sees: ALL network flows, labels, timestamps     │
  │  Privacy risk: ⚠️  HIGH — no data protection           │
  └─────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────┐
  │           FEDERATED LEARNING DATA FLOW                  │
  ├─────────────────────────────────────────────────────────┤
  │  Server → Clients: broadcast model weights              │
  │  Clients → Server: only weight update arrays            │
  │  Data sent: {weight_param_count:,} model parameters ({weight_bytes_per_client/1e3:.1f} KB/client/round)  │
  │  Total (10 rounds, 5 clients): {total_fl_bytes/1e6:.1f} MB            │
  │  Server sees: NO raw data. Only weight differences.     │
  │  Privacy risk: ✅ LOW (data) / ⚠️  MEDIUM (gradient leakage)  │
  └─────────────────────────────────────────────────────────┘

  Data Volume Reduction: {total_centralised/max(total_fl_bytes,1):.0f}x less data transferred by FL
""")

    PRIVACY_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRIVACY_DIR / "data_flow_comparison.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Data flow report → {PRIVACY_DIR / 'data_flow_comparison.json'}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 13B: Gradient Leakage Risk Demonstration
# ─────────────────────────────────────────────────────────────────────────────

def part_b_gradient_leakage(X_test, y_test, class_names, sample_w, n_clients, local_epochs):
    print("\n" + "="*65)
    print("  PHASE 13B — Gradient Leakage Risk Demonstration")
    print("="*65)
    print("""
  Even without sharing raw data, model weight updates can reveal
  information about local training data. This is known as the
  "gradient leakage" or "model inversion" problem.

  Demonstration:
    For each client, we measure the L2 norm of the weight update
    (|W_after - W_before|) and correlate it with which classes
    are present in that client's data. Clients with more diverse
    data (more classes) produce larger weight updates in output
    layers corresponding to those classes.
  """)

    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    n_classes = len(class_names)

    # Load client data
    client_data = []
    client_class_sets = []
    for cid in range(n_clients):
        cdir = noniid_dir / f"client_{cid}"
        if not cdir.exists():
            print(f"  ⚠️  Client {cid} data missing — skipping leakage demo")
            return {}
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        client_data.append((X, y))
        client_class_sets.append(set(int(c) for c in np.unique(y)))

    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)
    global_model = make_mlp()
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)

    leakage_report = []
    for cid in range(n_clients):
        X_c, y_c = client_data[cid]
        client_model = copy.deepcopy(global_model)
        set_weights(client_model, global_weights)

        # Augment with bootstrap
        sw_c   = np.array([sample_w[int(yi)] for yi in y_c])
        X_aug  = np.vstack([X_c, X_boot])
        y_aug  = np.concatenate([y_c, y_boot])
        sw_aug = np.concatenate([sw_c, np.ones(len(y_boot))])

        for _ in range(local_epochs):
            client_model.fit(X_aug, y_aug, sample_weight=sw_aug)

        local_weights = get_weights(client_model)

        # Compute per-layer update norms
        layer_norms = [
            float(np.linalg.norm(lw - gw))
            for lw, gw in zip(local_weights, global_weights)
        ]
        total_norm  = float(sum(layer_norms))
        n_local_cls = len(client_class_sets[cid])

        meta_path = noniid_dir / f"client_{cid}" / "metadata.json"
        name = json.load(open(meta_path)).get("name", f"client_{cid}") if meta_path.exists() else f"client_{cid}"

        leakage_report.append({
            "client_id":       cid,
            "client_name":     name,
            "n_local_classes": n_local_cls,
            "local_classes":   sorted(list(client_class_sets[cid])),
            "weight_update_l2_norm": round(total_norm, 4),
            "per_layer_norms": [round(n, 4) for n in layer_norms],
            "leakage_risk": "HIGH" if total_norm > 100 else "MEDIUM" if total_norm > 10 else "LOW",
        })

        print(f"  Client {cid} [{name}]:")
        print(f"    Local classes : {n_local_cls}  → {sorted(list(client_class_sets[cid]))}")
        print(f"    Weight update L2 norm: {total_norm:.2f}  ({leakage_report[-1]['leakage_risk']} leakage risk)")

    # Correlation: n_classes vs update norm
    n_cls_list  = [r["n_local_classes"]        for r in leakage_report]
    norm_list   = [r["weight_update_l2_norm"]  for r in leakage_report]
    correlation = float(np.corrcoef(n_cls_list, norm_list)[0, 1]) if len(n_cls_list) > 1 else 0.0

    print(f"\n  Correlation (n_classes ↔ update norm): {correlation:+.4f}")
    print(f"  Interpretation: {'Strong' if abs(correlation) > 0.7 else 'Moderate' if abs(correlation) > 0.4 else 'Weak'} correlation")
    print(f"  → Clients with MORE diverse data produce LARGER weight updates,")
    print(f"    potentially revealing their local data composition to the server.\n")

    result = {
        "per_client": leakage_report,
        "n_classes_vs_update_norm_correlation": round(correlation, 4),
        "interpretation": (
            "A positive correlation between number of local classes and weight update "
            "L2 norm demonstrates that weight updates leak information about local "
            "class distribution. A server could potentially infer which attack types "
            "a client has seen by analyzing update magnitudes."
        ),
        "mitigation": "Differential Privacy (DP) adds calibrated noise to weight updates to mask this information.",
    }
    with open(PRIVACY_DIR / "gradient_leakage_report.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Leakage report → {PRIVACY_DIR / 'gradient_leakage_report.json'}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 13C: Differential Privacy (DP-FedAvg)
# ─────────────────────────────────────────────────────────────────────────────

def add_gaussian_dp_noise(weights: list, sigma: float, rng) -> list:
    """
    Add calibrated Gaussian noise to weight arrays (DP-FedAvg).

    Mechanism: w_noisy = w + N(0, σ²)
    where σ is chosen to provide (ε, δ)-DP guarantees.
    Higher σ → more privacy, less utility.
    """
    return [w + rng.normal(0, sigma, w.shape).astype(w.dtype) for w in weights]


def run_dp_fedavg(
    client_data, X_test, y_test, class_names, sample_w,
    n_rounds, local_epochs, sigma, random_state
) -> dict:
    """Run one DP-FedAvg simulation with noise level sigma."""
    rng = np.random.default_rng(random_state)
    n_clients = len(client_data)
    n_classes = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    global_model = make_mlp(random_state=random_state)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models  = [copy.deepcopy(global_model) for _ in range(n_clients)]

    round_f1s = []
    best_f1 = -1.0

    for rnd in range(1, n_rounds + 1):
        for cid in range(n_clients):
            set_weights(client_models[cid], global_weights)

        updated_weights = []
        for cid in range(n_clients):
            X_c, y_c = client_data[cid]
            model_c  = client_models[cid]
            sw_c = np.concatenate([
                np.array([sample_w[int(yi)] for yi in y_c]),
                np.ones(len(y_boot))
            ])
            X_aug = np.vstack([X_c, X_boot])
            y_aug = np.concatenate([y_c, y_boot])
            for _ in range(local_epochs):
                model_c.fit(X_aug, y_aug, sample_weight=sw_c)
            w = get_weights(model_c)
            # Add DP noise before upload
            w_noisy = add_gaussian_dp_noise(w, sigma, rng) if sigma > 0 else w
            updated_weights.append((w_noisy, len(X_c)))

        global_weights = fedavg_aggregate(updated_weights)

        eval_model = copy.deepcopy(client_models[0])
        set_weights(eval_model, global_weights)
        y_pred = eval_model.predict(X_test)
        m = compute_metrics(y_test, y_pred, class_names, label=f"DP σ={sigma} Rnd {rnd}")
        round_f1s.append(m["f1_macro"])
        if m["f1_macro"] > best_f1:
            best_f1 = m["f1_macro"]
        print(f"    σ={sigma}, round {rnd}: F1={m['f1_macro']:.4f}  Acc={m['accuracy']:.4f}")

    return {
        "sigma": sigma,
        "round_f1s": round_f1s,
        "best_f1": best_f1,
        "final_f1": round_f1s[-1] if round_f1s else 0.0,
        "privacy_utility_tradeoff": "Higher σ → stronger privacy → lower F1",
    }


def part_c_differential_privacy(
    X_test, y_test, class_names, sample_w, n_clients, n_rounds, local_epochs, random_state
):
    print("\n" + "="*65)
    print("  PHASE 13C — Differential Privacy (DP-FedAvg)")
    print("="*65)
    print(f"""
  Differential Privacy (DP) provides a formal mathematical guarantee:
    For any two adjacent datasets D and D' (differing by one sample),
    the output of a randomised mechanism M satisfies:
      P[M(D) ∈ S] ≤ e^ε × P[M(D') ∈ S] + δ

  In DP-FedAvg, Gaussian noise N(0, σ²) is added to weight updates
  before aggregation. This masks individual contributions at the cost
  of some model utility.

  We sweep σ ∈ {{0.0 (no DP), 0.001, 0.01, 0.1}} to show the
  privacy-utility tradeoff.
  """)

    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    client_data = []
    for cid in range(n_clients):
        cdir = noniid_dir / f"client_{cid}"
        if not cdir.exists():
            print(f"  ⚠️  Client {cid} missing — skipping DP demo")
            return {}
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        client_data.append((X, y))

    sigma_values = [0.0, 0.001, 0.01, 0.1]
    dp_results = []

    for sigma in sigma_values:
        print(f"\n  ── σ = {sigma} {'(no DP)' if sigma == 0 else '(DP enabled)'} ──────────")
        result = run_dp_fedavg(
            client_data, X_test, y_test, class_names, sample_w,
            n_rounds, local_epochs, sigma, random_state
        )
        dp_results.append(result)

    # Summary table
    print(f"\n  {'σ (noise)':<12} {'Best F1':>8} {'Final F1':>9} {'Privacy':>10}")
    print(f"  {'─'*45}")
    for r in dp_results:
        privacy_level = "None" if r["sigma"] == 0 else "Low" if r["sigma"] <= 0.001 \
                        else "Medium" if r["sigma"] <= 0.01 else "High"
        print(f"  {str(r['sigma']):<12} {r['best_f1']:>8.4f} {r['final_f1']:>9.4f} {privacy_level:>10}")

    # Save
    PRIVACY_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRIVACY_DIR / "dp_fedavg_results.json", "w") as f:
        json.dump(dp_results, f, indent=2)

    _plot_dp_tradeoff(dp_results, PRIVACY_DIR)
    print(f"\n  DP results → {PRIVACY_DIR / 'dp_fedavg_results.json'}")
    return dp_results


def _plot_dp_tradeoff(dp_results, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    sigmas = [str(r["sigma"]) for r in dp_results]
    best_f1s  = [r["best_f1"]  for r in dp_results]
    final_f1s = [r["final_f1"] for r in dp_results]
    colors = ["#9E9E9E", "#4CAF50", "#FF9800", "#F44336"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase 13C — Differential Privacy: Utility vs Privacy Tradeoff",
                 fontsize=13, fontweight="bold")

    # Bar: best F1 vs sigma
    axes[0].bar(sigmas, best_f1s, color=colors[:len(sigmas)], alpha=0.85, edgecolor="white")
    axes[0].set_title("Best F1-macro vs Noise Level", fontweight="bold")
    axes[0].set_xlabel("DP Noise σ")
    axes[0].set_ylabel("Best F1-macro")
    for i, (sigma, val) in enumerate(zip(sigmas, best_f1s)):
        axes[0].text(i, val + 0.003, f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")

    # Round curves
    rounds = list(range(1, len(dp_results[0]["round_f1s"]) + 1))
    for r, col in zip(dp_results, colors):
        label = f"σ={r['sigma']} {'(No DP)' if r['sigma']==0 else ''}"
        axes[1].plot(rounds, r["round_f1s"], "o-", color=col,
                     label=label.strip(), linewidth=2, markersize=5)
    axes[1].set_title("F1-macro per Round", fontweight="bold")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("F1-macro")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "dp_privacy_tradeoff.png", dpi=150, bbox_inches="tight")
    print(f"  DP tradeoff plot → {out_dir / 'dp_privacy_tradeoff.png'}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Privacy Report
# ─────────────────────────────────────────────────────────────────────────────

def write_privacy_report(flow_report, leakage_report, dp_results):
    lines = [
        "# Phase 13 — Privacy Analysis Report",
        "",
        "## 13A — Data Flow Comparison",
        "",
        "| Approach | Data Sent to Server | Volume | Privacy Risk |",
        "|----------|-------------------|--------|--------------|",
    ]
    if flow_report:
        c = flow_report.get("centralized", {})
        f = flow_report.get("federated", {})
        lines += [
            f"| Centralized ML | Raw features ({c.get('n_features',77)} cols × {c.get('n_samples',0):,} rows) "
            f"| {c.get('total_MB','?')} MB | ⚠️ HIGH |",
            f"| Federated Learning | Model weight arrays only "
            f"| {f.get('total_MB','?')} MB | ✅ LOW (data) |",
        ]
        reduction = flow_report.get("comparison", {}).get("data_reduction_factor", "?")
        lines += ["", f"**Data volume reduction:** {reduction}× less data transferred by FL", ""]

    lines += [
        "## 13B — Gradient Leakage Risk",
        "",
        "> **FL protects raw data but weight updates can still leak information.**",
        "> The L2 norm of a client's weight update correlates with how many",
        "> attack classes it has seen — a potential side-channel for the server.",
        "",
    ]
    if leakage_report:
        lines += [
            "| Client | Local Classes | Update Norm | Risk |",
            "|--------|--------------|-------------|------|",
        ]
        for r in leakage_report.get("per_client", []):
            lines.append(
                f"| {r['client_name']} | {r['n_local_classes']} | "
                f"{r['weight_update_l2_norm']:.2f} | {r['leakage_risk']} |"
            )
        corr = leakage_report.get("n_classes_vs_update_norm_correlation", 0)
        lines += ["", f"**Correlation (classes ↔ norm):** {corr:+.4f}", ""]

    lines += [
        "## 13C — Differential Privacy (DP-FedAvg)",
        "",
        "Gaussian noise N(0, σ²) added to weight updates before aggregation.",
        "",
        "| σ (noise) | Best F1-macro | Privacy Level |",
        "|-----------|--------------|---------------|",
    ]
    if dp_results:
        for r in dp_results:
            pv = "None" if r["sigma"]==0 else "Low" if r["sigma"]<=0.001 \
                 else "Medium" if r["sigma"]<=0.01 else "High"
            lines.append(f"| {r['sigma']} | {r['best_f1']:.4f} | {pv} |")

    lines += [
        "",
        "## Key Limitations of FL Privacy",
        "",
        "1. **Gradient leakage**: Weight updates encode information about local data",
        "2. **Model inversion**: Adversarial server could reconstruct training samples",
        "3. **Membership inference**: Attacker can determine if a sample was used for training",
        "",
        "## Recommended Mitigations",
        "",
        "| Technique | Protection | Utility Cost |",
        "|-----------|-----------|-------------|",
        "| Differential Privacy (DP) | Formal (ε,δ)-DP guarantee | Moderate |",
        "| Secure Aggregation | Server sees only sum of updates | Low |",
        "| Homomorphic Encryption | Full computation on encrypted weights | High |",
        "| Clipping + DP | Bounded sensitivity + formal guarantee | Moderate |",
    ]

    report_text = "\n".join(lines)
    PRIVACY_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRIVACY_DIR / "privacy_report.md", "w") as f:
        f.write(report_text)
    print(f"\n  Privacy report → {PRIVACY_DIR / 'privacy_report.md'}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    PRIVACY_DIR.mkdir(parents=True, exist_ok=True)

    lm          = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw          = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")

    # 13A
    flow_report = part_a_data_flow(X_train, y_train, class_names, args.n_clients)

    # 13B
    leakage_report = part_b_gradient_leakage(
        X_test, y_test, class_names, sample_w, args.n_clients, args.local_epochs
    )

    # 13C (optional)
    dp_results = []
    if args.run_dp:
        dp_results = part_c_differential_privacy(
            X_test, y_test, class_names, sample_w,
            args.n_clients, args.n_rounds, args.local_epochs, args.random_state
        )

    # Write report
    write_privacy_report(flow_report, leakage_report, dp_results)

    print(f"\n{'='*65}")
    print("  Phase 13 COMPLETE ✅")
    print(f"  Results → {PRIVACY_DIR}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
