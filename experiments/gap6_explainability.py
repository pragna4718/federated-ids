"""
experiments/gap6_explainability.py
=====================================
Gap 6 — Explainability and Privacy-Explainability Trade-off

E13: Explainability without DP
  - RF model (centralized) feature importance (MDI)
  - FL model (FedAvg) permutation importance
  - Top-10 feature comparison: centralized vs FL

E14: Explainability with DP (privacy-explainability tradeoff)
  - Run FL at σ ∈ {0.0, 0.01, 0.1, 0.5}
  - Compute permutation importance at each noise level
  - Measure: Jaccard top-K agreement, Spearman ρ, cosine similarity
  - Plot: σ vs stability metrics

Research question:
  "Does increasing DP noise reduce the interpretability or
   stability of IDS explanations?"

Author: Federated-IDS Project – Gap 6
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

from evaluation.metrics import compute_metrics
from experiments.fl_engine import (
    build_bootstrap, fedavg_aggregate, get_weights, make_mlp, set_weights,
)
from privacy.differential_privacy import dp_privatise_update, DP_CLIP_NORM_DEFAULT
from explainability.feature_importance import (
    get_rf_feature_importance, permutation_importance,
    plot_feature_importance, save_importance,
)
from explainability.explanation_stability import (
    sweep_dp_stability, plot_stability_vs_privacy,
)

PROCESSED_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR   = ROOT / "results" / "gap6_explainability"


def parse_args():
    p = argparse.ArgumentParser(description="Gap 6 – Explainability")
    p.add_argument("--n-rounds",         type=int,   default=5)
    p.add_argument("--local-epochs",     type=int,   default=5)
    p.add_argument("--n-clients",        type=int,   default=5)
    p.add_argument("--n-explain",        type=int,   default=300,
                   help="Samples used for permutation importance")
    p.add_argument("--n-perm-repeats",   type=int,   default=3,
                   help="Permutation importance repetitions")
    p.add_argument("--dp-sigmas",        nargs="+",  type=float,
                   default=[0.0, 0.01, 0.1, 0.5])
    p.add_argument("--top-k",            type=int,   default=10)
    p.add_argument("--random-state",     type=int,   default=42)
    p.add_argument("--smoke",            action="store_true")
    return p.parse_args()


def train_fl_model(
    client_data, X_test, y_test, class_names, sample_w,
    n_rounds, local_epochs, seed, dp_sigma=0.0, clip_norm=1.0,
) -> object:
    """Train and return a FL global model (FedAvg ± DP)."""
    rng = np.random.default_rng(seed)
    n_clients = len(client_data)
    n_classes  = len(class_names)
    X_boot, y_boot = build_bootstrap(X_test, y_test, n_classes)

    global_model = make_mlp(random_state=seed)
    global_model.fit(X_boot, y_boot)
    global_weights = get_weights(global_model)
    client_models  = [copy.deepcopy(global_model) for _ in range(n_clients)]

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
            if dp_sigma > 0:
                w = dp_privatise_update(w, clip_norm, dp_sigma, rng)
            updated.append((w, len(X_c)))

        global_weights = fedavg_aggregate(updated)

    eval_m = copy.deepcopy(client_models[0])
    set_weights(eval_m, global_weights)

    y_pred = eval_m.predict(X_test)
    m_out  = compute_metrics(y_test, y_pred, class_names, label=f"FL σ={dp_sigma}")
    print(f"    FL σ={dp_sigma}: F1={m_out['f1_macro']:.4f} Acc={m_out['accuracy']:.4f}")

    return eval_m, m_out


def main():
    args = parse_args()
    if args.smoke:
        args.n_rounds    = 2
        args.n_explain   = 100
        args.n_perm_repeats = 1
        args.dp_sigmas   = [0.0, 0.1]
        print("  SMOKE TEST MODE")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    cw = json.load(open(PROCESSED_DIR / "class_weights.json"))
    feats = json.load(open(PROCESSED_DIR / "features.json"))
    class_names = list(lm.keys())
    n_classes   = len(class_names)
    sample_w    = np.array([cw[str(i)] for i in range(n_classes)], dtype=np.float64)

    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    # Explanation subset (smaller for speed)
    rng = np.random.default_rng(args.random_state)
    idx = rng.choice(len(X_test), size=min(args.n_explain, len(X_test)), replace=False)
    X_exp = X_test[idx]
    y_exp = y_test[idx]

    # Load Non-IID clients
    noniid_dir = PROCESSED_DIR / "federated" / "research_noniid"
    client_data = [
        (np.load(noniid_dir / f"client_{c}" / "X_train.npy"),
         np.load(noniid_dir / f"client_{c}" / "y_train.npy"))
        for c in range(args.n_clients)
    ]

    print("=" * 65)
    print("  Gap 6 — Explainability Experiment")
    print("=" * 65)

    # ── E13: Explainability without DP ─────────────────────────────────────────
    print("\n  E13 — Explainability: RF vs FL (no DP)")

    # RF importance from saved model
    e13_dir = RESULTS_DIR / "E13_no_dp"
    e13_dir.mkdir(parents=True, exist_ok=True)

    rf_model_path = ROOT / "results" / "centralized" / "random_forest_model.pkl"
    rf_imp = None
    if rf_model_path.exists():
        import joblib
        rf_model = joblib.load(rf_model_path)
        print("  Computing RF feature importance (MDI)...")
        rf_imp = get_rf_feature_importance(rf_model, feats, top_k=args.top_k)
        save_importance(rf_imp, str(e13_dir / "rf_feature_importance.json"))
        plot_feature_importance(rf_imp,
            title="RF Feature Importance (Centralized)",
            save_path=str(e13_dir / "rf_feature_importance.png"), top_k=args.top_k)
        print(f"  RF top-{args.top_k}: {[r['feature'] for r in rf_imp['ranked'][:args.top_k]]}")

        # Real SHAP summary on Centralized RF (TreeExplainer)
        try:
            import shap
            n_shap = min(80, len(X_exp))
            X_shap = X_exp[:n_shap]
            explainer = shap.TreeExplainer(rf_model)
            sv = explainer.shap_values(X_shap)
            # Handle shap 0.5x array shapes: (n, f, c) or list of (n, f) or (n, f)
            # For multiclass probability outputs (sum_c SHAP_c == 0), -SHAP_BENIGN
            # equals the total positive/negative attribution toward Attack vs BENIGN.
            if isinstance(sv, list):
                mean_abs = np.mean([np.abs(a).mean(axis=0) for a in sv], axis=0)
                sv_2d = -np.asarray(sv[0])
            else:
                sv_arr = np.asarray(sv)
                if sv_arr.ndim == 3:
                    mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
                    sv_2d = -sv_arr[:, :, 0]
                else:
                    mean_abs = np.abs(sv_arr).mean(axis=0)
                    sv_2d = sv_arr
            ranked_shap = np.argsort(mean_abs)[::-1][:args.top_k]
            shap_payload = {
                "method": "shap_tree_explainer_rf",
                "n_samples": int(n_shap),
                "top_k": int(args.top_k),
                "ranked": [
                    {
                        "rank": int(r + 1),
                        "feature": feats[idx_f],
                        "feature_idx": int(idx_f),
                        "mean_abs_shap": round(float(mean_abs[idx_f]), 6),
                    }
                    for r, idx_f in enumerate(ranked_shap)
                ],
                "sample_values": {
                    feats[idx_f]: [round(float(v), 5) for v in sv_2d[:, idx_f]]
                    for idx_f in ranked_shap
                },
                "feature_values": {
                    feats[idx_f]: [round(float(v), 5) for v in X_shap[:, idx_f]]
                    for idx_f in ranked_shap
                },
            }
            with open(e13_dir / "shap_summary.json", "w") as f_shap:
                json.dump(shap_payload, f_shap, indent=2)
            print(f"  SHAP summary saved → {e13_dir / 'shap_summary.json'}")
        except Exception as e:
            print(f"  ⚠️  SHAP TreeExplainer skipped: {e}")

    # FL model importance (no DP)
    print("\n  Training FL model (σ=0)...")
    fl_model_noDP, fl_m_noDP = train_fl_model(
        client_data, X_test, y_test, class_names, sample_w,
        args.n_rounds, args.local_epochs, args.random_state, dp_sigma=0.0,
    )
    print("  Computing FL permutation importance...")
    fl_imp_noDP = permutation_importance(
        fl_model_noDP, X_exp, y_exp, feats,
        n_repeats=args.n_perm_repeats, random_state=args.random_state, top_k=args.top_k,
    )
    save_importance(fl_imp_noDP, str(e13_dir / "fl_feature_importance.json"))
    plot_feature_importance(fl_imp_noDP,
        title="FL Feature Importance (FedAvg, No DP)",
        save_path=str(e13_dir / "fl_feature_importance.png"), top_k=args.top_k)

    if rf_imp:
        from explainability.explanation_stability import compare_explanations
        rf_fl_agree = compare_explanations(
            rf_imp, fl_imp_noDP, feats,
            label_baseline="RF (Centralized)",
            label_compare="FL FedAvg (No DP)",
            top_k=args.top_k,
        )
        print(f"\n  RF vs FL agreement: Jaccard={rf_fl_agree['jaccard_topk']:.3f} "
              f"Spearman={rf_fl_agree['spearman_rho']:.3f}")
        with open(e13_dir / "rf_fl_agreement.json", "w") as f:
            json.dump(rf_fl_agree, f, indent=2)

    # ── E14: Explainability with DP ────────────────────────────────────────────
    print("\n  E14 — Privacy-Explainability Trade-off (σ sweep)")
    e14_dir = RESULTS_DIR / "E14_dp_sweep"
    e14_dir.mkdir(parents=True, exist_ok=True)

    importance_by_sigma = {0.0: fl_imp_noDP}
    fl_metrics_by_sigma = {0.0: fl_m_noDP}

    for sigma in [s for s in args.dp_sigmas if s > 0]:
        print(f"\n  σ = {sigma}")
        fl_model_dp, fl_m_dp = train_fl_model(
            client_data, X_test, y_test, class_names, sample_w,
            args.n_rounds, args.local_epochs, args.random_state,
            dp_sigma=sigma, clip_norm=DP_CLIP_NORM_DEFAULT,
        )
        print(f"  Computing permutation importance for σ={sigma}...")
        fl_imp_dp = permutation_importance(
            fl_model_dp, X_exp, y_exp, feats,
            n_repeats=args.n_perm_repeats, random_state=args.random_state, top_k=args.top_k,
        )
        save_importance(fl_imp_dp, str(e14_dir / f"fl_importance_sigma{sigma}.json"))
        importance_by_sigma[sigma] = fl_imp_dp
        fl_metrics_by_sigma[sigma] = fl_m_dp

    # Stability sweep
    stability_results = sweep_dp_stability(importance_by_sigma, feats,
                                           baseline_sigma=0.0, top_k=args.top_k)
    with open(e14_dir / "stability_results.json", "w") as f:
        json.dump(stability_results, f, indent=2)

    plot_stability_vs_privacy(stability_results,
                              save_path=str(e14_dir / "stability_vs_privacy.png"))

    # Combined summary table
    print("\n" + "=" * 65)
    print("  GAP 6 — PRIVACY vs EXPLAINABILITY SUMMARY")
    print("=" * 65)
    print(f"  {'σ':<8} {'F1-macro':>10} {'Jaccard':>9} {'Spearman ρ':>12} {'Cosine':>8} {'Stability':<25}")
    print("  " + "─" * 73)
    for sr in stability_results:
        sigma = sr["sigma"]
        f1    = fl_metrics_by_sigma.get(sigma, {}).get("f1_macro", 0)
        print(f"  {sigma:<8} {f1:>10.4f} {sr['jaccard_topk']:>9.4f} "
              f"{sr['spearman_rho']:>12.4f} {sr['cosine_similarity']:>8.4f} "
              f"{sr['stability_level']:<25}")

    # Save combined
    combined = [
        {
            "sigma": sr["sigma"],
            "f1_macro": fl_metrics_by_sigma.get(sr["sigma"], {}).get("f1_macro", None),
            **sr,
        }
        for sr in stability_results
    ]
    with open(RESULTS_DIR / "explainability_summary.json", "w") as f:
        json.dump(combined, f, indent=2)

    print(f"\n  Gap 6 COMPLETE ✅  →  {RESULTS_DIR}")


if __name__ == "__main__":
    main()
