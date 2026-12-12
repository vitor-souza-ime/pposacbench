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

# Methodological schematic: not empirical data.
fig, ax = plt.subplots(figsize=(11, 4.4)); ax.axis("off")
boxes = [
    (0.02, 0.57, 0.27, 0.30, "PPO (on-policy)", "Current policy\n↓\nRollout batch\n↓\nClipped actor–critic update"),
    (0.37, 0.57, 0.27, 0.30, "SAC (off-policy)", "Environment transitions\n↓\nReplay buffer\n↓\nStochastic actor + twin Q critics"),
    (0.72, 0.57, 0.26, 0.30, "Common evaluation", "Fixed reset seeds\n↓\nDeterministic actions\n↓\nEpisode-level metrics"),
]
for x, y, w, h, title, body in boxes:
    ax.text(x+w/2, y+h/2, title + "\n\n" + body, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.7", facecolor="white", edgecolor="black", linewidth=1.2),
            transform=ax.transAxes)
for x1, x2 in [(0.29, 0.37), (0.64, 0.72)]:
    ax.annotate("", xy=(x2, 0.72), xytext=(x1, 0.72), xycoords=ax.transAxes,
                textcoords=ax.transAxes, arrowprops=dict(arrowstyle="->", lw=1.4))
ax.text(0.5, 0.22, "Shared benchmark controls: environment version, 256–256 hidden-layer widths, Tanh activation,\ntraining budget, training-seed set, evaluation-seed set, and device.",
        ha="center", va="center", fontsize=10, transform=ax.transAxes)
fig.tight_layout()
fig.savefig(FIG / "ppo_sac_method_architecture.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "ppo_sac_method_architecture.svg", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
steps = [
    (0.08, "Fixed configuration\n& paired seeds"),
    (0.30, "PPO / SAC\ntraining runs"),
    (0.52, "Common deterministic\nevaluation"),
    (0.74, "Episode-level CSV\n& run metadata"),
    (0.93, "Seed-level statistics\n& figures"),
]
for x, label in steps:
    ax.text(x, 0.55, label, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor="black"),
            transform=ax.transAxes)
for (x1, _), (x2, _) in zip(steps[:-1], steps[1:]):
    ax.annotate("", xy=(x2-0.07, 0.55), xytext=(x1+0.07, 0.55),
                xycoords=ax.transAxes, textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", lw=1.3))
ax.text(0.5, 0.12, "All ten planned runs must complete before manuscript-grade aggregate analysis",
        ha="center", va="center", fontsize=9, transform=ax.transAxes)
fig.tight_layout()
fig.savefig(FIG / "benchmark_workflow.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "benchmark_workflow.svg", bbox_inches="tight")
plt.close(fig)
