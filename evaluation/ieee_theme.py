"""
evaluation/ieee_theme.py
========================
Unified IEEE Conference Visualization Theme, Color Palette, and Export System.

Provides consistent styling across Matplotlib/Seaborn static paper figures
(300 DPI PNG, PDF, SVG) and Plotly interactive dashboard charts.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

FIGURE_SUBDIRS = [
    "architecture",
    "federated_learning",
    "aggregation",
    "differential_privacy",
    "zero_day",
    "concept_drift",
    "explainability",
    "fairness",
    "computational_cost",
]

# Colorblind-safe, high-contrast IEEE publication palette
PALETTE: Dict[str, str] = {
    "fedavg": "#1D4ED8",          # Royal Blue
    "fedprox": "#7C3AED",         # Deep Violet
    "centralized": "#334155",     # Slate Charcoal
    "coordinate_median": "#059669",  # Emerald Green
    "trimmed_mean": "#D97706",    # Amber
    "danger": "#DC2626",          # Crimson Red
    "cyan": "#0891B2",            # Teal / Cyan
    "muted": "#94A3B8",           # Cool Grey
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "subtext": "#475569",
}

CLIENT_COLORS: List[str] = [
    "#1D4ED8",  # Client 0 - ISP / Cloud
    "#059669",  # Client 1 - Enterprise IT
    "#7C3AED",  # Client 2 - Web-Facing
    "#D97706",  # Client 3 - Financial / Critical Infra
    "#0891B2",  # Client 4 - Balanced SOC
]

METHOD_MARKERS: Dict[str, str] = {
    "fedavg": "o",
    "fedprox": "s",
    "centralized": "^",
    "coordinate_median": "D",
    "trimmed_mean": "v",
    "danger": "X",
}


def ensure_figure_dirs(base_dir: Optional[Path] = None) -> Path:
    """Create results/figures/<category> subdirectories and return base path."""
    root = Path(base_dir) if base_dir else FIGURES_DIR
    root.mkdir(parents=True, exist_ok=True)
    for sub in FIGURE_SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def apply_ieee_style() -> None:
    """Configure Matplotlib/Seaborn rcParams for IEEE conference quality."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": PALETTE["text"],
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.color": PALETTE["subtext"],
        "ytick.color": PALETTE["subtext"],
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.95,
        "legend.fontsize": 8.5,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_ieee_figure(
    fig: plt.Figure,
    category: str,
    stem: str,
    base_dir: Optional[Path] = None,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
    close: bool = True,
) -> List[Path]:
    """
    Save a Matplotlib figure into results/figures/<category>/<stem>.{png,pdf,svg}.

    Parameters
    ----------
    fig      : Matplotlib Figure object.
    category : Subdirectory under results/figures/.
    stem     : Base filename without extension.
    base_dir : Optional override for results/figures root.
    formats  : Output formats to export.
    dpi      : Raster resolution for PNG (default 300).
    close    : Close figure after saving.
    """
    root = ensure_figure_dirs(base_dir)
    out_dir = root / category
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    for fmt in formats:
        out_path = out_dir / f"{stem}.{fmt}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.08, "facecolor": "#FFFFFF"}
        if fmt.lower() == "png":
            kwargs["dpi"] = dpi
        fig.savefig(out_path, **kwargs)
        saved.append(out_path)

    if close:
        plt.close(fig)
    return saved
