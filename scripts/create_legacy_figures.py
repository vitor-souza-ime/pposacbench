"""Regenerate English legacy-data plots and methodological schematics.

Uses only aggregate values preserved in data/legacy. It does not reconstruct
missing episode-level records or learning curves.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = pd.read_csv(ROOT / "data/legacy/legacy_single_run_summary.csv")
FIG.mkdir(exist_ok=True)

PLOTS = [
    ("episode_reward", "Mean episode return", "Legacy single-run comparison: episode return", "legacy_reward_comparison"),
    ("max_forward_displacement", "Maximum forward displacement (m)", "Legacy single-run comparison: forward displacement", "legacy_forward_displacement"),
    ("training_time", "Training wall-clock time (min)", "Legacy single-run comparison: training time", "legacy_training_time_comparison"),
]
for metric, ylabel, title, filename in PLOTS:
    subset = DATA[DATA.metric == metric].copy()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    bars = ax.bar(subset.algorithm, subset.value, alpha=0.82)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for bar, value in zip(bars, subset.value):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{value:,.2f}", ha="center", va="bottom")
    fig.text(0.5, 0.015, "Historical single training run per algorithm; no uncertainty estimates or hardware manifest.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / f"{filename}.png", dpi=300)
    fig.savefig(FIG / f"{filename}.svg")
    plt.close(fig)

# The Mermaid-style methodological diagrams are maintained as editable sources in
# docs/diagrams/*.mmd and rendered SVGs in docs/diagrams/ and figures/.
# This script intentionally regenerates only the three historical aggregate plots.
