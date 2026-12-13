"""
dashboard/results_loader.py
===========================
Centralized experimental results and dataset provenance loader.

Reads actual JSON/NPY artifacts from `results/` and `dataset/processed/` so
both IEEE paper figures (`evaluation/research_figures.py`) and the Streamlit
dashboard (`dashboard/app.py`) stay strictly synchronized and never present
simulated values as real experimental results.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"


def _load_json(path: Path) -> Optional[Any]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_label_and_feature_metadata() -> Tuple[Dict[str, int], Dict[int, str], List[str]]:
    lm = _load_json(PROCESSED_DIR / "label_mapping.json") or {}
    rev = {int(v): k for k, v in lm.items()}
    feats = _load_json(PROCESSED_DIR / "features.json") or []
    return lm, rev, feats


def load_noniid_client_distribution(
    split_name: str = "research_noniid",
    n_clients: int = 5,
) -> Dict[str, Any]:
    """
    Load exact per-client class sample counts from dataset/processed/federated/<split_name>.
    """
    lm, rev_lm, _ = load_label_and_feature_metadata()
    class_names = [rev_lm[i] for i in sorted(rev_lm.keys())] if rev_lm else []
    split_dir = PROCESSED_DIR / "federated" / split_name

    clients: List[Dict[str, Any]] = []
    matrix = []
    for cid in range(n_clients):
        cdir = split_dir / f"client_{cid}"
        y_path = cdir / "y_train.npy"
        if not y_path.exists():
            continue
        y_c = np.load(y_path)
        meta = _load_json(cdir / "metadata.json") or {}
        cname = meta.get("name", f"Client {cid}")
        counts = [int((y_c == cls_idx).sum()) for cls_idx in sorted(rev_lm.keys())]
        matrix.append(counts)
        clients.append({
            "client_id": cid,
            "name": cname,
            "n_samples": int(len(y_c)),
            "counts": counts,
        })

    return {
        "split_name": split_name,
        "class_names": class_names,
        "clients": clients,
        "matrix": np.array(matrix, dtype=int) if matrix else np.zeros((0, len(class_names)), dtype=int),
    }


def load_all_experimental_results() -> Dict[str, Any]:
    """
    Load all available experimental JSON artifacts into a single structured dict.
    Missing files remain None so callers can show explicit availability status.
    """
    data: Dict[str, Any] = {
        "centralized_rf": _load_json(RESULTS_DIR / "centralized" / "random_forest_metrics.json"),
        "fl_iid_final": _load_json(RESULTS_DIR / "comparison" / "fl_iid" / "fl_final_metrics.json"),
        "fl_iid_rounds": _load_json(RESULTS_DIR / "comparison" / "fl_iid" / "fl_round_metrics.json"),
        "fl_noniid_final": _load_json(RESULTS_DIR / "federated" / "research_noniid" / "fl_final_metrics.json"),
        "fl_noniid_rounds": _load_json(RESULTS_DIR / "federated" / "research_noniid" / "fl_round_metrics.json"),
        "fl_fedprox_final": _load_json(RESULTS_DIR / "comparison" / "fl_fedprox" / "fl_final_metrics.json")
        or _load_json(RESULTS_DIR / "phase12_noniid" / "fedprox_mu0.01" / "fl_final_metrics.json"),
        "fl_fedprox_rounds": _load_json(RESULTS_DIR / "comparison" / "fl_fedprox" / "fl_round_metrics.json")
        or _load_json(RESULTS_DIR / "phase12_noniid" / "fedprox_mu0.01" / "fl_round_metrics.json"),
        "comparison": _load_json(RESULTS_DIR / "comparison" / "experiment_comparison.json"),
        "phase12_degradation": _load_json(RESULTS_DIR / "phase12_noniid" / "degradation_analysis.json"),
        "gap1_summary": _load_json(RESULTS_DIR / "gap1_heterogeneity" / "heterogeneity_comparison.json"),
        "gap2_summary": _load_json(RESULTS_DIR / "gap2_privacy_security" / "privacy_security_comparison.json"),
        "gap2_benchmark": _load_json(RESULTS_DIR / "gap2_aggregation_benchmark" / "aggregation_benchmark.json"),
        "gap4_summary": _load_json(RESULTS_DIR / "gap4_zero_day" / "zero_day_summary.json"),
        "gap5_summary": _load_json(RESULTS_DIR / "gap5_concept_drift" / "drift_summary.json"),
        "gap6_summary": _load_json(RESULTS_DIR / "gap6_explainability" / "explainability_summary.json"),
        "gap6_rf_imp": _load_json(RESULTS_DIR / "gap6_explainability" / "E13_no_dp" / "rf_feature_importance.json"),
        "gap6_fl_imp": _load_json(RESULTS_DIR / "gap6_explainability" / "E13_no_dp" / "fl_feature_importance.json"),
        "gap6_rf_fl_agree": _load_json(RESULTS_DIR / "gap6_explainability" / "E13_no_dp" / "rf_fl_agreement.json"),
        "gap6_shap": _load_json(RESULTS_DIR / "gap6_explainability" / "E13_no_dp" / "shap_summary.json"),
        "gap6_stability": _load_json(RESULTS_DIR / "gap6_explainability" / "E14_dp_sweep" / "stability_results.json"),
    }

    # Per-gap client metrics & round curves
    gap1_clients: Dict[str, Any] = {}
    gap1_rounds: Dict[str, Any] = {}
    gap1_dir = RESULTS_DIR / "gap1_heterogeneity"
    if gap1_dir.exists():
        for exp_dir in sorted(gap1_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            seed_dirs = sorted([d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("seed_")])
            if not seed_dirs:
                continue
            cm = _load_json(seed_dirs[0] / "client_metrics.json")
            rm = _load_json(seed_dirs[0] / "fl_round_metrics.json")
            if cm:
                gap1_clients[exp_dir.name] = cm
            if rm:
                gap1_rounds[exp_dir.name] = rm
    data["gap1_clients"] = gap1_clients
    data["gap1_rounds"] = gap1_rounds

    # Gap 2 per-run client metrics
    gap2_clients: Dict[str, Any] = {}
    gap2_dir = RESULTS_DIR / "gap2_privacy_security"
    if gap2_dir.exists():
        for run_dir in sorted(gap2_dir.iterdir()):
            if run_dir.is_dir():
                cm = _load_json(run_dir / "client_metrics.json")
                if cm:
                    gap2_clients[run_dir.name] = cm
    data["gap2_clients"] = gap2_clients

    # Gap 4 per-run zero-day reports & rounds
    gap4_reports: Dict[str, Any] = {}
    gap4_rounds: Dict[str, Any] = {}
    gap4_dir = RESULTS_DIR / "gap4_zero_day"
    if gap4_dir.exists():
        for run_dir in sorted(gap4_dir.iterdir()):
            if run_dir.is_dir():
                rep = _load_json(run_dir / "zero_day_report.json")
                rm = _load_json(run_dir / "fl_round_metrics.json")
                if rep:
                    gap4_reports[run_dir.name] = rep
                if rm:
                    gap4_rounds[run_dir.name] = rm
    data["gap4_reports"] = gap4_reports
    data["gap4_rounds"] = gap4_rounds

    # Gap 5 per-run drift round curves & analysis
    gap5_runs: Dict[str, Any] = {}
    gap5_dir = RESULTS_DIR / "gap5_concept_drift"
    if gap5_dir.exists():
        for run_dir in sorted(gap5_dir.iterdir()):
            if run_dir.is_dir():
                rm = _load_json(run_dir / "fl_round_metrics.json")
                da = _load_json(run_dir / "drift_analysis.json")
                if rm or da:
                    gap5_runs[run_dir.name] = {"rounds": rm or [], "analysis": da or {}}
    data["gap5_runs"] = gap5_runs

    return data
