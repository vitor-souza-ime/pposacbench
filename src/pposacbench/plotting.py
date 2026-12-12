"""Generate English-language figures from replicated run CSV files."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .statistics import METRICS

LABELS = {
    "episode_reward": "Mean episode return",
    "max_forward_displacement_m": "Maximum forward displacement (m)",
    "episode_length_steps": "Episode length (steps)",
}


def plot_learning_curves(checkpoints_csv: str | Path, output_dir: str | Path) -> list[Path]:
    data = pd.read_csv(checkpoints_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric in METRICS:
        seed_means = data.groupby(["algorithm", "training_seed", "checkpoint_timesteps"], as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        for algorithm, group in seed_means.groupby("algorithm"):
            summary = group.groupby("checkpoint_timesteps")[metric].agg(["mean", "std"]).reset_index()
            x = summary["checkpoint_timesteps"].to_numpy()
            mean = summary["mean"].to_numpy()
            sd = summary["std"].fillna(0).to_numpy()
            ax.plot(x, mean, marker="o", linewidth=1.8, markersize=3, label=algorithm)
            if len(group["training_seed"].unique()) > 1:
                ax.fill_between(x, mean - sd, mean + sd, alpha=0.18)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel(LABELS[metric])
        ax.set_title(f"Learning curve: {LABELS[metric]}")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = out / f"learning_curve_{metric}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        outputs.append(path)
    return outputs


def plot_final_comparison(summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    summary = pd.read_csv(summary_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric in METRICS:
        subset = summary[summary["metric"] == metric]
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        x = np.arange(len(subset))
        means = subset["mean_of_seed_means"].to_numpy(dtype=float)
        low = subset["bootstrap_ci95_low"].to_numpy(dtype=float)
        high = subset["bootstrap_ci95_high"].to_numpy(dtype=float)
        has_ci = np.isfinite(low).all() and np.isfinite(high).all()
        yerr = np.vstack([means - low, high - means]) if has_ci else None
        ax.bar(x, means, yerr=yerr, capsize=4 if has_ci else 0, alpha=0.8)
        ax.set_xticks(x, subset["algorithm"].tolist())
        ax.set_ylabel(LABELS[metric])
        ax.set_title(f"Final comparison: {LABELS[metric]}")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = out / f"final_comparison_{metric}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        outputs.append(path)
    return outputs
