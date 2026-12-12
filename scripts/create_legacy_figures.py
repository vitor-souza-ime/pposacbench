"""Regenerate English-language figures from explicitly labelled legacy aggregates."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = pd.read_csv(ROOT / "data/legacy/legacy_single_run_summary.csv")
FIG.mkdir(exist_ok=True)

for metric, ylabel, title, filename, unit in [
    ("episode_reward", "Mean episode return", "Legacy single-run comparison: episode return", "legacy_reward_comparison.png", ""),
    ("max_forward_displacement", "Maximum forward displacement (m)", "Legacy single-run comparison: forward displacement", "legacy_forward_displacement.png", " m"),
]:
    subset = DATA[DATA.metric == metric]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    bars = ax.bar(subset.algorithm, subset.value, alpha=0.82)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, subset.value):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.2f}{unit}", ha="center", va="bottom")
    fig.text(0.5, 0.015, "Historical aggregate values; one training run per algorithm; no uncertainty estimates available.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / filename, dpi=300)
    fig.savefig(FIG / filename.replace(".png", ".svg"))
    plt.close(fig)

# The predecessor episode-length learning curve is retained as a static figure artifact.

# Workflow diagram: methodological illustration, not empirical data.
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axis("off")
steps = [(0.08, "Fixed configuration\n& training seeds"), (0.30, "PPO / SAC\ntraining runs"), (0.52, "Common deterministic\nevaluation seeds"), (0.74, "Episode-level CSV\n& run metadata"), (0.93, "Seed-level statistics\n& figures")]
for x, label in steps:
    ax.text(x, 0.55, label, ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor="black"), transform=ax.transAxes)
for (x1, _), (x2, _) in zip(steps[:-1], steps[1:]):
    ax.annotate("", xy=(x2-0.07, 0.55), xytext=(x1+0.07, 0.55), xycoords=ax.transAxes, textcoords=ax.transAxes, arrowprops=dict(arrowstyle="->", lw=1.3))
ax.text(0.5, 0.12, "Same environment version, network width, activation, device, and evaluation seed set", ha="center", va="center", fontsize=9, transform=ax.transAxes)
fig.tight_layout()
fig.savefig(FIG / "benchmark_workflow.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "benchmark_workflow.svg", bbox_inches="tight")
plt.close(fig)
