"""Generate English-language figures from real replicated experiment CSVs."""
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


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_learning_curves(summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    data = pd.read_csv(summary_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        subset = data[data.metric == metric]
        for algorithm, group in subset.groupby("algorithm"):
            group = group.sort_values("checkpoint_timesteps")
            x = group.checkpoint_timesteps.to_numpy()
            mean = group["mean"].to_numpy(dtype=float)
            low = group.ci95_low.to_numpy(dtype=float)
            high = group.ci95_high.to_numpy(dtype=float)
            line, = ax.plot(x, mean, marker="o", markersize=3, linewidth=1.8, label=algorithm)
            if np.isfinite(low).all() and np.isfinite(high).all():
                ax.fill_between(x, low, high, color=line.get_color(), alpha=0.18)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel(LABELS[metric])
        ax.set_title(f"Learning curve: {LABELS[metric]}")
        ax.grid(True, alpha=0.25); ax.legend(frameon=False)
        outputs.append(_save(fig, out / f"learning_curve_{metric}.png"))
    return outputs


def plot_final_seed_distributions(per_seed_csv: str | Path, summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    per_seed = pd.read_csv(per_seed_csv); summary = pd.read_csv(summary_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        algs = [a for a in ["PPO", "SAC"] if a in set(per_seed.algorithm)]
        for i, algorithm in enumerate(algs):
            values = per_seed.loc[per_seed.algorithm == algorithm, metric].to_numpy(dtype=float)
            jitter = np.linspace(-0.07, 0.07, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(np.full(len(values), i) + jitter, values, alpha=0.85, label=f"{algorithm} seed means")
            row = summary[(summary.algorithm == algorithm) & (summary.metric == metric)]
            if not row.empty:
                mean = float(row.iloc[0].mean_of_seed_means)
                low = float(row.iloc[0].bootstrap_ci95_low); high = float(row.iloc[0].bootstrap_ci95_high)
                if np.isfinite(low) and np.isfinite(high):
                    ax.errorbar(i, mean, yerr=[[mean-low], [high-mean]], fmt="D", capsize=5, color="black")
                else:
                    ax.scatter([i], [mean], marker="D", color="black")
        ax.set_xticks(range(len(algs)), algs); ax.set_ylabel(LABELS[metric])
        ax.set_title(f"Final performance across training seeds: {LABELS[metric]}")
        ax.grid(axis="y", alpha=0.25)
        outputs.append(_save(fig, out / f"final_seed_distribution_{metric}.png"))
    return outputs


def plot_training_times(metadata_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(metadata_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    algs = [a for a in ["PPO", "SAC"] if a in set(data.algorithm)]
    for i, algorithm in enumerate(algs):
        vals = data.loc[data.algorithm == algorithm, "training_seconds_excluding_evaluations"].to_numpy(dtype=float) / 60.0
        jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i) + jitter, vals, label=algorithm, alpha=0.85)
        if len(vals): ax.hlines(np.mean(vals), i-0.18, i+0.18, linewidth=2)
    ax.set_xticks(range(len(algs)), algs); ax.set_ylabel("Training time excluding periodic evaluation (min)")
    ax.set_title("Training wall-clock time across seeds"); ax.grid(axis="y", alpha=0.25)
    return _save(fig, out / "training_wall_clock_by_seed.png")


def plot_learning_auc(auc_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(auc_csv); data = data[data.metric == "episode_reward"]
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    algs = [a for a in ["PPO", "SAC"] if a in set(data.algorithm)]
    for i, algorithm in enumerate(algs):
        vals = data.loc[data.algorithm == algorithm, "observed_interval_auc_mean"].to_numpy(dtype=float)
        jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i) + jitter, vals, label=algorithm, alpha=0.85)
        if len(vals): ax.hlines(np.mean(vals), i-0.18, i+0.18, linewidth=2)
    ax.set_xticks(range(len(algs)), algs); ax.set_ylabel("Time-normalized reward-curve AUC (return)")
    ax.set_title("Observed-interval learning-curve area across seeds"); ax.grid(axis="y", alpha=0.25)
    return _save(fig, out / "learning_curve_auc_by_seed.png")


def plot_episode_outcomes(per_seed_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(per_seed_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    algs = [a for a in ["PPO", "SAC"] if a in set(data.algorithm)]
    term = [data.loc[data.algorithm == a, "terminated"].mean() for a in algs]
    trunc = [data.loc[data.algorithm == a, "truncated"].mean() for a in algs]
    x = np.arange(len(algs)); ax.bar(x, term, label="Terminated")
    ax.bar(x, trunc, bottom=term, label="Truncated")
    ax.set_xticks(x, algs); ax.set_ylim(0, 1.05); ax.set_ylabel("Mean episode-outcome rate")
    ax.set_title("Final evaluation episode outcomes"); ax.legend(frameon=False); ax.grid(axis="y", alpha=0.25)
    return _save(fig, out / "episode_outcome_rates.png")


def plot_control_effort(per_seed_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(per_seed_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    algs = [a for a in ["PPO", "SAC"] if a in set(data.algorithm)]
    for i, algorithm in enumerate(algs):
        vals = data.loc[data.algorithm == algorithm, "rms_action"].to_numpy(dtype=float)
        jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i) + jitter, vals, alpha=0.85)
        if len(vals): ax.hlines(np.mean(vals), i-0.18, i+0.18, linewidth=2)
    ax.set_xticks(range(len(algs)), algs); ax.set_ylabel("RMS action-space command magnitude")
    ax.set_title("Control-command magnitude proxy across seeds"); ax.grid(axis="y", alpha=0.25)
    return _save(fig, out / "control_effort_proxy.png")


def plot_reward_displacement(per_seed_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(per_seed_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for algorithm, group in data.groupby("algorithm"):
        ax.scatter(group.max_forward_displacement_m, group.episode_reward, label=algorithm, alpha=0.85)
        for row in group.itertuples():
            ax.annotate(str(row.training_seed), (row.max_forward_displacement_m, row.episode_reward), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Maximum forward displacement (m)"); ax.set_ylabel("Mean episode return")
    ax.set_title("Final reward versus forward displacement by training seed")
    ax.legend(frameon=False); ax.grid(True, alpha=0.25)
    return _save(fig, out / "reward_vs_displacement.png")


def plot_reward_time_tradeoff(per_seed_csv: str | Path, metadata_csv: str | Path, output_dir: str | Path) -> Path:
    data = pd.read_csv(per_seed_csv).merge(pd.read_csv(metadata_csv), on=["algorithm", "training_seed"], how="inner")
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for algorithm, group in data.groupby("algorithm"):
        ax.scatter(group.training_seconds_excluding_evaluations / 60.0, group.episode_reward, label=algorithm, alpha=0.85)
    ax.set_xlabel("Training time excluding periodic evaluation (min)"); ax.set_ylabel("Mean episode return")
    ax.set_title("Final return versus training wall-clock time")
    ax.legend(frameon=False); ax.grid(True, alpha=0.25)
    return _save(fig, out / "reward_vs_training_time.png")


def plot_paired_differences(per_seed_csv: str | Path, output_dir: str | Path) -> list[Path]:
    data = pd.read_csv(per_seed_csv)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric in METRICS:
        wide = data.pivot(index="training_seed", columns="algorithm", values=metric)
        if not {"PPO", "SAC"}.issubset(wide.columns): continue
        diffs = (wide.SAC - wide.PPO).dropna()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.axhline(0, linewidth=1)
        ax.scatter(diffs.index.astype(str), diffs.values, s=55)
        ax.axhline(diffs.mean(), linestyle="--", linewidth=1.5, label=f"Mean paired difference = {diffs.mean():.3g}")
        ax.set_xlabel("Matched training seed"); ax.set_ylabel(f"SAC minus PPO: {LABELS[metric]}")
        ax.set_title(f"Paired seed differences: {LABELS[metric]}"); ax.legend(frameon=False); ax.grid(axis="y", alpha=0.25)
        outputs.append(_save(fig, out / f"paired_difference_{metric}.png"))
    return outputs
