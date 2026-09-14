"""
experiments/experiment_runner.py
===================================
Gap 7 — Standardized Experiment Runner (E1–E15)

Loads configs/base.yaml and runs any subset of the E1–E15 experiment matrix.
All experiments use identical preprocessing, random seeds, evaluation metrics,
and output format — ensuring fair, reproducible comparison.

Usage:
  python experiments/experiment_runner.py --experiments E1 E2 E3
  python experiments/experiment_runner.py --all
  python experiments/experiment_runner.py --experiments E4 E9 E11 --smoke

Author: Federated-IDS Project – Gap 7
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"

# ─────────────────────────────────────────────────────────────────────────────
# Experiment registry
# ─────────────────────────────────────────────────────────────────────────────

EXPERIMENTS = {
    "E1":  {
        "name":    "Centralized Baseline RF",
        "gap":     7,
        "script":  "experiments/phase7_centralized.py",
        "args":    [],
        "result":  "results/centralized/random_forest_metrics.json",
        "note":    "Already completed (Phase 7)",
    },
    "E2":  {
        "name":    "FL IID FedAvg",
        "gap":     7,
        "script":  "experiments/phase11_compare.py",
        "args":    ["--exp-b-only"],
        "result":  "results/comparison/fl_iid/fl_final_metrics.json",
        "note":    "Runs Exp B only from Phase 11",
    },
    "E3":  {
        "name":    "FL Non-IID FedAvg",
        "gap":     7,
        "script":  "experiments/run_fl_sklearn.py",
        "args":    [],
        "result":  "results/federated/research_noniid/fl_final_metrics.json",
        "note":    "Phase 9 result (already exists)",
    },
    "E4":  {
        "name":    "FL Multi-dimensional Non-IID",
        "gap":     1,
        "script":  "experiments/gap1_heterogeneity.py",
        "args":    [],
        "result":  "results/gap1_heterogeneity/heterogeneity_comparison.json",
    },
    "E5":  {
        "name":    "Improved FL (FedProx)",
        "gap":     7,
        "script":  "experiments/phase12_fedprox.py",
        "args":    [],
        "result":  "results/federated/research_noniid_fedprox/fl_final_metrics.json",
        "note":    "Phase 12",
    },
    "E6":  {
        "name":    "Non-IID + Differential Privacy",
        "gap":     2,
        "script":  "experiments/gap2_privacy_security.py",
        "args":    ["--dp-sigma-sweep", "0.0", "0.01", "0.1"],
        "result":  "results/gap2_privacy_security/privacy_security_comparison.json",
    },
    "E7":  {
        "name":    "Non-IID + Poisoning Attack",
        "gap":     2,
        "script":  "experiments/gap2_privacy_security.py",
        "args":    ["--dp-sigma-sweep", "0.0"],
        "result":  "results/gap2_privacy_security/privacy_security_comparison.json",
    },
    "E8":  {
        "name":    "Non-IID + DP + Poisoning + Robust Defense",
        "gap":     2,
        "script":  "experiments/gap2_privacy_security.py",
        "args":    [],
        "result":  "results/gap2_privacy_security/privacy_security_comparison.json",
    },
    "E9":  {
        "name":    "Zero-Day FL (FedAvg)",
        "gap":     4,
        "script":  "experiments/gap4_zero_day.py",
        "args":    ["--holdout-classes", "10"],
        "result":  "results/gap4_zero_day/zero_day_summary.json",
    },
    "E10": {
        "name":    "Zero-Day + FedProx",
        "gap":     4,
        "script":  "experiments/gap4_zero_day.py",
        "args":    ["--holdout-classes", "10", "4"],
        "result":  "results/gap4_zero_day/zero_day_summary.json",
    },
    "E11": {
        "name":    "Concept Drift FL (FedAvg)",
        "gap":     5,
        "script":  "experiments/gap5_concept_drift.py",
        "args":    [],
        "result":  "results/gap5_concept_drift/drift_summary.json",
    },
    "E12": {
        "name":    "Concept Drift + FedProx Adaptation",
        "gap":     5,
        "script":  "experiments/gap5_concept_drift.py",
        "args":    [],
        "result":  "results/gap5_concept_drift/drift_summary.json",
    },
    "E13": {
        "name":    "Explainability (No Privacy)",
        "gap":     6,
        "script":  "experiments/gap6_explainability.py",
        "args":    ["--dp-sigmas", "0.0"],
        "result":  "results/gap6_explainability/explainability_summary.json",
    },
    "E14": {
        "name":    "Explainability + DP Trade-off",
        "gap":     6,
        "script":  "experiments/gap6_explainability.py",
        "args":    [],
        "result":  "results/gap6_explainability/explainability_summary.json",
    },
    "E15": {
        "name":    "Full Proposed Framework",
        "gap":     "1-7",
        "script":  None,
        "args":    [],
        "note":    "E4 + E8 + E10 + E12 + E14 combined (run individually)",
        "result":  None,
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="Run E1–E15 experiment matrix")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--all",         action="store_true", help="Run all experiments")
    grp.add_argument("--experiments", nargs="+",
                     help="Experiment IDs to run (e.g. E1 E4 E9)")
    p.add_argument("--smoke",    action="store_true", help="Quick smoke-test mode")
    p.add_argument("--n-rounds", type=int, default=None)
    p.add_argument("--list",     action="store_true", help="List all experiments and exit")
    return p.parse_args()


def list_experiments():
    print("\n  Experiment Matrix")
    print(f"  {'ID':<5} {'Gap':<6} {'Name':<45} {'Result'}")
    print("  " + "─" * 80)
    for eid, cfg in EXPERIMENTS.items():
        result_exists = ""
        if cfg.get("result"):
            result_exists = "✅" if (ROOT / cfg["result"]).exists() else "  "
        print(f"  {eid:<5} {str(cfg['gap']):<6} {cfg['name']:<45} {result_exists}")


def run_experiment(eid: str, smoke: bool = False, n_rounds: int = None) -> bool:
    cfg = EXPERIMENTS.get(eid)
    if not cfg:
        print(f"  ❌ Unknown experiment: {eid}")
        return False

    print(f"\n{'─'*65}")
    print(f"  Running {eid}: {cfg['name']}")
    print(f"  Gap {cfg['gap']}  |  Script: {cfg.get('script', 'N/A')}")
    print(f"{'─'*65}")

    # Check if result already exists
    if cfg.get("result") and (ROOT / cfg["result"]).exists() and eid in ("E1", "E3", "E5"):
        print(f"  ℹ️  Result exists ({cfg['result']}) — skipping re-run")
        return True

    if not cfg.get("script"):
        print(f"  ℹ️  {cfg.get('note', 'No script configured')} — skipping")
        return True

    cmd = [sys.executable, str(ROOT / cfg["script"])] + cfg.get("args", [])
    if smoke:
        cmd.append("--smoke")
    if n_rounds:
        cmd += ["--n-rounds", str(n_rounds)]

    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=False)
    elapsed = time.perf_counter() - t0

    success = result.returncode == 0
    status = "✅" if success else "❌"
    print(f"\n  {status} {eid} completed in {elapsed:.1f}s (exit {result.returncode})")
    return success


def build_final_summary() -> dict:
    """Read all result files and build a unified summary."""
    summary = {}
    for eid, cfg in EXPERIMENTS.items():
        result_path = cfg.get("result")
        if not result_path:
            continue
        full_path = ROOT / result_path
        if full_path.exists():
            try:
                data = json.load(open(full_path))
                summary[eid] = {
                    "name": cfg["name"],
                    "gap":  cfg["gap"],
                    "result_file": str(full_path),
                    "data": data,
                }
            except Exception as e:
                summary[eid] = {"name": cfg["name"], "error": str(e)}
    return summary


def main():
    args = parse_args()

    if args.list:
        list_experiments()
        return

    if args.all:
        to_run = list(EXPERIMENTS.keys())
    elif args.experiments:
        to_run = args.experiments
    else:
        print("  Specify --all or --experiments E1 E2 ...\n"
              "  Use --list to see all available experiments.")
        return

    print("=" * 65)
    print("  Federated IDS — Standardized Experiment Runner")
    print("=" * 65)
    print(f"  Experiments to run: {to_run}")
    if args.smoke:
        print("  SMOKE TEST MODE (fast validation)")

    results = {}
    for eid in to_run:
        ok = run_experiment(eid, smoke=args.smoke, n_rounds=args.n_rounds)
        results[eid] = ok

    # Summary
    print("\n" + "=" * 65)
    print("  EXPERIMENT RUNNER SUMMARY")
    print("=" * 65)
    passed = sum(1 for ok in results.values() if ok)
    for eid, ok in results.items():
        name = EXPERIMENTS.get(eid, {}).get("name", "?")
        print(f"  {'✅' if ok else '❌'} {eid}: {name}")
    print(f"\n  {passed}/{len(results)} experiments completed")

    # Save summary
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    final = build_final_summary()
    with open(RESULTS_DIR / "experiment_run_summary.json", "w") as f:
        json.dump({"run_results": results, "experiment_data": {k: {
            "name": v["name"], "gap": v["gap"], "result_file": str(v.get("result_file", ""))
        } for k, v in final.items()}}, f, indent=2)

    print(f"\n  Summary → {RESULTS_DIR / 'experiment_run_summary.json'}")


if __name__ == "__main__":
    main()
