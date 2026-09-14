"""
experiments/phase12_fedprox.py
================================
Phase 12 — Address the Non-IID Problem

Two-part analysis:

  Part A: Quantify Non-IID Degradation
    - Compare IID FL (Exp B) vs Non-IID FL (Exp C) round-by-round
    - Compute the "Non-IID penalty" in F1-macro and accuracy
    - Plot the divergence curve

  Part B: FedProx as the Improvement Strategy
    - Implement FedProx (Li et al., 2020): adds proximal regularisation
      to local training: h_k(w) = F_k(w) + (μ/2)||w - w_global||²
    - Sweep μ ∈ {0.001, 0.01, 0.1} to find optimal proximal strength
    - Compare FedAvg Non-IID vs FedProx Non-IID vs IID baseline

FedProx proximal correction (applied after each local fit):
  w_k ← w_k - lr * μ * (w_k - w_global)

This penalises local drift and is the recommended first-line improvement
for Non-IID federated learning.

Usage:
  python experiments/phase12_fedprox.py
  python experiments/phase12_fedprox.py --mu 0.01 --n-rounds 10

Author: Federated-IDS Project – Phase 12
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_metrics, save_metrics
from experiments.fl_engine import run_fl_simulation

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results"
P12_DIR       = RESULTS_DIR / "phase12_noniid"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 12 – Non-IID Problem & FedProx")
    p.add_argument("--n-rounds",     type=int,   default=10)
    p.add_argument("--local-epochs", type=int,   default=5)
    p.add_argument("--n-clients",    type=int,   default=5)
    p.add_argument("--mu",           type=float, default=0.01)
    p.add_argument("--mu-sweep",     action="store_true",
                   help="Sweep mu in {0.001, 0.01, 0.1}")
    p.add_argument("--random-state", type=int,   default=42)
    p.add_argument("--skip-fedprox", action="store_true")
    return p.parse_args()


def load_existing_round_metrics(path: Path):
    if path.exists():
        return json.load(open(path))
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Part A: Quantify Non-IID Degradation
# ─────────────────────────────────────────────────────────────────────────────

def part_a_degradation_analysis():
    print("\n" + "="*65)
    print("  PHASE 12A — Non-IID Degradation Analysis")
    print("="*65)

    iid_path    = RESULTS_DIR / "comparison" / "fl_iid" / "fl_round_metrics.json"
    noniid_path = RESULTS_DIR / "federated" / "research_noniid" / "fl_round_metrics.json"

    iid_rounds    = load_existing_round_metrics(iid_path)
    noniid_rounds = load_existing_round_metrics(noniid_path)

    if not iid_rounds:
        print("  ⚠️  IID round metrics not found — run phase11_compare.py first")
        return {}
    if not noniid_rounds:
        print("  ⚠️  Non-IID round metrics not found — run run_fl_sklearn.py first")
        return {}

    n_rounds = min(len(iid_rounds), len(noniid_rounds))
    degradation = []
    print(f"\n  {'Round':<8} {'IID F1':>8} {'NonIID F1':>10} {'Penalty':>9} {'IID Acc':>8} {'NonIID Acc':>11}")
    print(f"  {'─'*60}")
    for i in range(n_rounds):
        r_iid    = iid_rounds[i]
        r_noniid = noniid_rounds[i]
        f1_iid    = r_iid.get("f1_macro", 0)
        f1_noniid = r_noniid.get("f1_macro", 0)
        penalty   = f1_iid - f1_noniid
        acc_iid   = r_iid.get("accuracy", 0)
        acc_noniid= r_noniid.get("accuracy", 0)
        print(f"  {r_iid['round']:<8} {f1_iid:>8.4f} {f1_noniid:>10.4f} {penalty:>+9.4f} "
              f"{acc_iid:>8.4f} {acc_noniid:>11.4f}")
        degradation.append({
            "round": r_iid["round"],
            "iid_f1": f1_iid,
            "noniid_f1": f1_noniid,
            "f1_penalty": round(penalty, 4),
            "iid_accuracy": acc_iid,
            "noniid_accuracy": acc_noniid,
            "acc_penalty": round(acc_iid - acc_noniid, 4),
        })

    avg_f1_penalty  = float(np.mean([d["f1_penalty"]  for d in degradation]))
    avg_acc_penalty = float(np.mean([d["acc_penalty"] for d in degradation]))
    print(f"\n  Average F1 penalty (IID - NonIID): {avg_f1_penalty:+.4f}")
    print(f"  Average Acc penalty:               {avg_acc_penalty:+.4f}")

    P12_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "degradation_per_round": degradation,
        "avg_f1_penalty":        round(avg_f1_penalty, 4),
        "avg_acc_penalty":       round(avg_acc_penalty, 4),
        "interpretation": (
            f"Non-IID data causes an average F1-macro penalty of "
            f"{avg_f1_penalty*100:.2f} percentage points per round "
            f"compared to IID. This confirms the Non-IID problem."
        ),
    }
    with open(P12_DIR / "degradation_analysis.json", "w") as f:
        json.dump(out, f, indent=2)

    _plot_degradation(iid_rounds, noniid_rounds, P12_DIR)
    print(f"\n  Degradation analysis saved → {P12_DIR / 'degradation_analysis.json'}")
    return out


def _plot_degradation(iid_rounds, noniid_rounds, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    n = min(len(iid_rounds), len(noniid_rounds))
    xs        = [r["round"] for r in iid_rounds[:n]]
    f1_iid    = [r.get("f1_macro", 0) for r in iid_rounds[:n]]
    f1_noniid = [r.get("f1_macro", 0) for r in noniid_rounds[:n]]
    acc_iid   = [r.get("accuracy", 0) for r in iid_rounds[:n]]
    acc_noniid= [r.get("accuracy", 0) for r in noniid_rounds[:n]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase 12A — Non-IID Degradation", fontsize=13, fontweight="bold")

    for ax, iid_vals, noniid_vals, title, ylabel in [
        (axes[0], f1_iid,  f1_noniid,  "F1-macro per Round",  "F1-macro"),
        (axes[1], acc_iid, acc_noniid, "Accuracy per Round",  "Accuracy"),
    ]:
        ax.plot(xs, iid_vals,    "o-", color="#4CAF50", label="IID FedAvg",    linewidth=2)
        ax.plot(xs, noniid_vals, "s--", color="#FF9800", label="Non-IID FedAvg", linewidth=2)
        ax.fill_between(xs, iid_vals, noniid_vals,
                        where=[i >= n for i in iid_vals],
                        alpha=0.15, color="red", label="Degradation")
        ax.fill_between(xs, iid_vals, noniid_vals, alpha=0.12, color="red")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "noniid_degradation_plot.png", dpi=150, bbox_inches="tight")
    print(f"  Degradation plot → {out_dir / 'noniid_degradation_plot.png'}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Part B: FedProx
# ─────────────────────────────────────────────────────────────────────────────

def part_b_fedprox(
    X_test, y_test, class_names, sample_w,
    n_clients, n_rounds, local_epochs, mu, random_state, skip
):
    print("\n" + "="*65)
    print(f"  PHASE 12B — FedProx (μ={mu}) on Non-IID Data")
    print("="*65)
    print("""
  FedProx Algorithm (Li et al., 2020)
  ─────────────────────────────────────
  Local objective for client k:
    h_k(w) = F_k(w) + (μ/2) * ||w - w_global||²

  The proximal term penalises local drift, making each client's
  update closer to the global model — especially helpful when
  local data distributions are heterogeneous (Non-IID).

  Proximal correction (applied after each local fit step):
    w_k ← w_k − lr × μ × (w_k − w_global)
  """)

    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    fedprox_dir = P12_DIR / f"fedprox_mu{mu}"

    if skip and (fedprox_dir / "fl_final_metrics.json").exists():
        print("  Skipping (--skip-fedprox set, results exist)")
        return json.load(open(fedprox_dir / "fl_final_metrics.json"))

    # Load client data
    client_data = []
    for cid in range(n_clients):
        cdir = noniid_dir / f"client_{cid}"
        X = np.load(cdir / "X_train.npy")
        y = np.load(cdir / "y_train.npy")
        meta = json.load(open(cdir / "metadata.json")) if (cdir / "metadata.json").exists() else {}
        print(f"    client_{cid} [{meta.get('name', cid)}]: {len(X):,} samples")
        client_data.append((X, y))

    result = run_fl_simulation(
        client_data     = client_data,
        X_test          = X_test,
        y_test          = y_test,
        class_names     = class_names,
        sample_weights  = sample_w,
        run_dir         = fedprox_dir,
        n_rounds        = n_rounds,
        local_epochs    = local_epochs,
        algorithm       = "fedprox",
        mu              = mu,
        random_state    = random_state,
        experiment_label= f"FedProx μ={mu} Non-IID",
    )
    return result["final_metrics"]


def mu_sweep(X_test, y_test, class_names, sample_w, n_clients, n_rounds,
             local_epochs, random_state):
    """Sweep μ ∈ {0.001, 0.01, 0.1} and pick best."""
    print("\n" + "="*65)
    print("  PHASE 12B — FedProx μ Hyperparameter Sweep")
    print("="*65)
    mu_values = [0.001, 0.01, 0.1]
    sweep_results = {}

    for mu in mu_values:
        print(f"\n  ── μ = {mu} ──────────────────────────────────")
        m = part_b_fedprox(
            X_test, y_test, class_names, sample_w,
            n_clients, n_rounds, local_epochs, mu, random_state, skip=False
        )
        sweep_results[str(mu)] = {
            "mu": mu,
            "f1_macro":  m.get("f1_macro"),
            "accuracy":  m.get("accuracy"),
            "fpr_macro": m.get("fpr_macro"),
            "best_round":     m.get("best_round"),
            "best_f1_macro":  m.get("best_f1_macro"),
        }

    print("\n  μ SWEEP RESULTS:")
    print(f"  {'μ':<10} {'F1-macro':>10} {'Accuracy':>10} {'FPR':>8} {'Best Rd':>8}")
    print(f"  {'─'*50}")
    best_mu, best_f1 = None, -1.0
    for mu_str, vals in sweep_results.items():
        print(f"  {mu_str:<10} {vals['f1_macro']:>10.4f} {vals['accuracy']:>10.4f} "
              f"{vals['fpr_macro']:>8.4f} {vals['best_round']:>8}")
        if vals["f1_macro"] > best_f1:
            best_f1, best_mu = vals["f1_macro"], float(mu_str)

    print(f"\n  Best μ: {best_mu} (F1={best_f1:.4f})")

    P12_DIR.mkdir(parents=True, exist_ok=True)
    with open(P12_DIR / "mu_sweep_results.json", "w") as f:
        json.dump({"sweep": sweep_results, "best_mu": best_mu, "best_f1": best_f1}, f, indent=2)

    return sweep_results, best_mu


def compare_fedavg_vs_fedprox(mu: float, out_dir: Path) -> None:
    """Plot FedAvg vs FedProx round curves."""
    fedavg_path  = RESULTS_DIR / "federated" / "research_noniid" / "fl_round_metrics.json"
    fedprox_path = P12_DIR / f"fedprox_mu{mu}" / "fl_round_metrics.json"

    fedavg_rounds  = load_existing_round_metrics(fedavg_path)
    fedprox_rounds = load_existing_round_metrics(fedprox_path)

    if not fedavg_rounds or not fedprox_rounds:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    n = min(len(fedavg_rounds), len(fedprox_rounds))
    xs = [r["round"] for r in fedavg_rounds[:n]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Phase 12B — FedAvg vs FedProx (μ={mu}) on Non-IID Data",
                 fontsize=13, fontweight="bold")

    for metric, ylabel, ax in [
        ("f1_macro",  "F1-macro",  axes[0]),
        ("accuracy",  "Accuracy",  axes[1]),
        ("fpr_macro", "FPR",       axes[2]),
    ]:
        av = [r.get(metric, 0) for r in fedavg_rounds[:n]]
        px = [r.get(metric, 0) for r in fedprox_rounds[:n]]
        ax.plot(xs, av, "s--", color="#FF9800", label="FedAvg",         linewidth=2)
        ax.plot(xs, px, "^-",  color="#E91E63", label=f"FedProx μ={mu}", linewidth=2)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fedavg_vs_fedprox.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  FedAvg vs FedProx plot → {out_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    P12_DIR.mkdir(parents=True, exist_ok=True)

    lm          = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw          = json.load(open(PROCESSED_DIR / "class_weights.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    print(f"  Test set: {len(X_test):,} samples")

    # Part A
    degradation = part_a_degradation_analysis()

    # Part B
    if args.mu_sweep:
        sweep_results, best_mu = mu_sweep(
            X_test, y_test, class_names, sample_w,
            args.n_clients, args.n_rounds, args.local_epochs, args.random_state
        )
        final_mu = best_mu
    else:
        final_mu = args.mu
        fedprox_metrics = part_b_fedprox(
            X_test, y_test, class_names, sample_w,
            args.n_clients, args.n_rounds, args.local_epochs,
            args.mu, args.random_state, args.skip_fedprox
        )

    # Compare FedAvg vs FedProx
    compare_fedavg_vs_fedprox(final_mu, P12_DIR)

    # Summary
    fedavg_m  = json.load(open(RESULTS_DIR / "federated" / "research_noniid" / "fl_final_metrics.json")) \
                if (RESULTS_DIR / "federated" / "research_noniid" / "fl_final_metrics.json").exists() else {}
    fedprox_m = json.load(open(P12_DIR / f"fedprox_mu{final_mu}" / "fl_final_metrics.json")) \
                if (P12_DIR / f"fedprox_mu{final_mu}" / "fl_final_metrics.json").exists() else {}

    if fedavg_m and fedprox_m:
        print("\n" + "="*65)
        print("  PHASE 12 — FEDAVG vs FEDPROX SUMMARY")
        print("="*65)
        print(f"  {'Metric':<25} {'FedAvg':>10} {'FedProx':>10} {'Improvement':>12}")
        print(f"  {'─'*60}")
        for key, label in [
            ("f1_macro",  "F1-macro"),
            ("accuracy",  "Accuracy"),
            ("fpr_macro", "FPR (macro)"),
            ("fnr_macro", "FNR (macro)"),
        ]:
            av = fedavg_m.get(key, 0)
            px = fedprox_m.get(key, 0)
            diff = px - av
            sign = "+" if diff > 0 else ""
            print(f"  {label:<25} {av:>10.4f} {px:>10.4f} {sign}{diff:>+11.4f}")
        print(f"\n  FedProx μ = {final_mu}")
        print(f"  Average Non-IID F1 penalty: "
              f"{degradation.get('avg_f1_penalty', 0)*100:.2f} pp")

    print(f"\n{'='*65}")
    print("  Phase 12 COMPLETE ✅")
    print(f"  Results → {P12_DIR}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
