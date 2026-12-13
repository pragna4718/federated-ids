"""
evaluation/visualizer.py
========================
Phase 15 — Export static Matplotlib/Seaborn plots for report artifacts.

Delegates to `evaluation.research_figures.generate_all_ieee_figures` so that
exported plots use actual experimental results and follow IEEE conference
publication standards (300 DPI PNG, PDF, SVG) rather than hardcoded values.
"""

import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ieee_theme import FIGURES_DIR
from evaluation.research_figures import generate_all_ieee_figures


def export_all_plots(output_dir: Optional[Path] = None) -> List[Path]:
    """Generate and save all IEEE-grade figures from experimental results."""
    target_dir = Path(output_dir) if output_dir else FIGURES_DIR
    exported = generate_all_ieee_figures(base_dir=target_dir)
    saved_paths: List[Path] = []
    for paths in exported.values():
        saved_paths.extend(paths)
    return saved_paths


if __name__ == "__main__":
    paths = export_all_plots()
    print(f"IEEE research plots exported successfully ({len(paths)} files).")
