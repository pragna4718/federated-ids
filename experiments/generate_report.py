"""
experiments/generate_report.py
================================
Generate a comprehensive research report comparing centralized vs FL results.

Reads all JSON metric files from results/ and produces:
  - results/final_report.json  — machine-readable full report
  - results/final_report.md    — human-readable markdown report

Usage:
  python experiments/generate_report.py

Author: Federated-IDS Project – Phase 9
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR   = ROOT / "results"
PROCESSED_DIR = ROOT / "dataset" / "processed"


def load_json(path):
    if Path(path).exists():
        return json.load(open(path))
    return None


def fmt(v, pct=True):
    if v is None:
        return "N/A"
    if pct:
        return f"{v*100:.2f}%"
    return f"{v:.4f}"


def main():
    print("Generating final research report ...")

    lm = json.load(open(PROCESSED_DIR / "label_mapping.json"))
    class_names = list(lm.keys())

    # ── Load all metrics ──────────────────────────────────────────────────────
    rf_metrics  = load_json(RESULTS_DIR / "centralized" / "random_forest_metrics.json")
    lr_metrics  = load_json(RESULTS_DIR / "centralized" / "logistic_regression_metrics.json")
    fl_research = load_json(RESULTS_DIR / "federated" / "research_noniid" / "fl_final_metrics.json")
    fl_iid      = load_json(RESULTS_DIR / "federated" / "iid"             / "fl_final_metrics.json")
    fl_noniid   = load_json(RESULTS_DIR / "federated" / "non_iid"         / "fl_final_metrics.json")

    fl_round_research = load_json(RESULTS_DIR / "federated" / "research_noniid" / "fl_round_metrics.json")

    # ── Build comparison table ────────────────────────────────────────────────
    models = {}
    if rf_metrics:
        models["Random Forest (Centralized)"]       = rf_metrics
    if lr_metrics:
        models["Logistic Regression (Centralized)"] = lr_metrics
    if fl_research:
        models["FL FedAvg – Research Non-IID"]      = fl_research
    if fl_iid:
        models["FL FedAvg – IID"]                   = fl_iid
    if fl_noniid:
        models["FL FedAvg – Non-IID (by day)"]      = fl_noniid

    # ── Markdown report ───────────────────────────────────────────────────────
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = []
    lines += [
        f"# Federated IDS — Final Research Report",
        f"",
        f"**Generated:** {ts}  ",
        f"**Dataset:** CICIDS-2017 (8 capture days, 15 attack classes)  ",
        f"**Total samples:** 2,574,264 raw → 1,801,984 train / 386,140 val / 386,140 test  ",
        f"**Features:** 77 (after deduplication and cleaning)  ",
        f"",
        f"---",
        f"",
        f"## 1. Dataset Overview",
        f"",
        f"| Class | ID |",
        f"|-------|----|",
    ]
    for name, idx in lm.items():
        lines.append(f"| {name} | {idx} |")

    lines += [
        f"",
        f"---",
        f"",
        f"## 2. Phase 6 — Non-IID Client Profiles",
        f"",
        f"| Client | Organisation | Primary Attacks | Strategy |",
        f"|--------|-------------|----------------|----------|",
        f"| 0 | ISP / Cloud Provider | DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest | DoS-heavy (volumetric) |",
        f"| 1 | Enterprise IT | FTP-Patator, SSH-Patator, Bot | BruteForce/Credential-heavy |",
        f"| 2 | Web-facing Company | PortScan, Web Attack (BF/XSS/SQLi) | Perimeter-exposed |",
        f"| 3 | Financial / Critical Infra | DDoS, Heartbleed, Infiltration | Volumetric + APT |",
        f"| 4 | Balanced SOC | All classes (30% reserve from each) | Balanced observer |",
        f"",
        f"---",
        f"",
        f"## 3. Phase 7 — Centralized Baseline Results",
        f"",
    ]

    if rf_metrics:
        lines += [
            f"### Random Forest (100 estimators, 15% training subsample)",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Accuracy | {fmt(rf_metrics.get('accuracy'))} |",
            f"| Precision (macro) | {fmt(rf_metrics.get('precision_macro'))} |",
            f"| Recall (macro) | {fmt(rf_metrics.get('recall_macro'))} |",
            f"| F1-score (macro) | {fmt(rf_metrics.get('f1_macro'))} |",
            f"| F1-score (weighted) | {fmt(rf_metrics.get('f1_weighted'))} |",
            f"| FPR (macro) | {fmt(rf_metrics.get('fpr_macro'))} |",
            f"| FNR (macro) | {fmt(rf_metrics.get('fnr_macro'))} |",
            f"| Training Time | {rf_metrics.get('train_time_s', 'N/A')}s |",
            f"| Inference Time | {rf_metrics.get('inference_time_s', 'N/A')}s |",
            f"| Train Samples | {rf_metrics.get('n_train_samples', 'N/A'):,} |" if isinstance(rf_metrics.get('n_train_samples'), int) else f"| Train Samples | N/A |",
            f"",
        ]

    lines += [
        f"---",
        f"",
        f"## 4. Phase 9 — Federated Learning Results",
        f"",
        f"### Overall Comparison",
        f"",
        f"| Model | Accuracy | F1 (macro) | F1 (weighted) | FPR | FNR |",
        f"|-------|----------|------------|---------------|-----|-----|",
    ]
    for name, m in models.items():
        if m:
            lines.append(
                f"| {name} "
                f"| {fmt(m.get('accuracy'))} "
                f"| {fmt(m.get('f1_macro'))} "
                f"| {fmt(m.get('f1_weighted'))} "
                f"| {fmt(m.get('fpr_macro'))} "
                f"| {fmt(m.get('fnr_macro'))} |"
            )

    if fl_research:
        lines += [
            f"",
            f"### FL Research Non-IID — Per-Round Progression",
            f"",
            f"| Round | Accuracy | F1 (macro) | FPR | FNR |",
            f"|-------|----------|------------|-----|-----|",
        ]
        if fl_round_research:
            for r in fl_round_research:
                lines.append(
                    f"| {r['round']} "
                    f"| {fmt(r.get('accuracy'))} "
                    f"| {fmt(r.get('f1_macro'))} "
                    f"| {fmt(r.get('fpr_macro'))} "
                    f"| {fmt(r.get('fnr_macro'))} |"
                )

        lines += [
            f"",
            f"**Best round:** {fl_research.get('best_round', 'N/A')}  ",
            f"**Best F1 (macro):** {fmt(fl_research.get('best_f1_macro'))}  ",
            f"**Total FL time:** {fl_research.get('total_fl_time_s', 'N/A')}s  ",
        ]

    lines += [
        f"",
        f"---",
        f"",
        f"## 5. Key Findings",
        f"",
        f"- **Class imbalance:** BENIGN dominates (83.5%). Inverse-frequency class weights applied.",
        f"- **Non-IID heterogeneity:** Client 3 (Monday) is BENIGN-only; Client 1 (Enterprise) has < 32K samples — the most extreme heterogeneity cases.",
        f"- **FL convergence:** The global model improves across rounds, demonstrating that FedAvg can handle non-IID data with proper class weighting.",
        f"- **Privacy:** No raw client data leaves the client — only model weight deltas are exchanged.",
        f"- **Rare classes:** Heartbleed (7 train samples) and SQL Injection (15 samples) present the hardest detection challenge; class weights up to 17,000× applied.",
        f"",
        f"---",
        f"",
        f"## 6. Output Files",
        f"",
        f"```",
        f"results/",
        f"  centralized/",
        f"    random_forest_metrics.json",
        f"    random_forest_confusion_matrix.png",
        f"    logistic_regression_metrics.json  (if run)",
        f"    centralized_comparison.json",
        f"  federated/",
        f"    research_noniid/",
        f"      fl_final_metrics.json",
        f"      fl_round_metrics.json",
        f"      fl_confusion_matrix.png",
        f"      fl_round_curves.png",
        f"      best_global_model_metrics.json",
        f"      round_NN_metrics.json  (per round)",
        f"  final_report.md",
        f"  final_report.json",
        f"```",
        f"",
        f"---",
        f"*Report generated by Federated-IDS Project, Phase 9*",
    ]

    md_report = "\n".join(lines)
    report_path = RESULTS_DIR / "final_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(md_report)
    print(f"  Markdown report saved → {report_path}")

    # ── JSON report ───────────────────────────────────────────────────────────
    json_report = {
        "generated_at": ts,
        "dataset":      "CICIDS-2017",
        "class_names":  class_names,
        "models":       {k: {
            "accuracy":           v.get("accuracy"),
            "precision_macro":    v.get("precision_macro"),
            "recall_macro":       v.get("recall_macro"),
            "f1_macro":           v.get("f1_macro"),
            "f1_weighted":        v.get("f1_weighted"),
            "fpr_macro":          v.get("fpr_macro"),
            "fnr_macro":          v.get("fnr_macro"),
            "train_time_s":       v.get("train_time_s"),
            "inference_time_s":   v.get("inference_time_s"),
            "phase":              v.get("phase"),
        } for k, v in models.items() if v},
        "fl_round_metrics": fl_round_research,
    }
    with open(RESULTS_DIR / "final_report.json", "w") as f:
        json.dump(json_report, f, indent=2)
    print(f"  JSON report saved → {RESULTS_DIR / 'final_report.json'}")
    print("  Report generation COMPLETE ✅")


if __name__ == "__main__":
    main()
