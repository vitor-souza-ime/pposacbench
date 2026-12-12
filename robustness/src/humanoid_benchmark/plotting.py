"""Figures generated only from episode-level experimental CSV files."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .statistics import bootstrap_mean_ci

METRICS = {
    "episode_reward": "Episode return",
    "mean_forward_speed_m_s": "Mean forward speed (m/s)",
    "max_forward_displacement_m": "Maximum forward displacement (m)",
    "positive_mechanical_work_j": "Positive mechanical work (J)",
    "cost_of_transport": "Cost of transport",
    "survived_horizon": "Survival to time limit",
}


def plot_learning_curves(checkpoints: pd.DataFrame, out_dir: Path) -> None:
    if checkpoints.empty:
        return
    seed_level = checkpoints.groupby(
        ["algorithm", "training_seed", "checkpoint_timesteps"], as_index=False
    )["episode_reward"].mean()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for algorithm, group in seed_level.groupby("algorithm"):
        summary = group.groupby("checkpoint_timesteps")["episode_reward"]
        x = np.asarray(sorted(group["checkpoint_timesteps"].unique()), dtype=float)
        means, lows, highs = [], [], []
        for step in x:
            values = group.loc[group["checkpoint_timesteps"] == step, "episode_reward"].to_numpy()
            means.append(float(np.mean(values)))
            lo, hi = bootstrap_mean_ci(values, seed=100 + int(step) % 10000)
            lows.append(lo); highs.append(hi)
        ax.plot(x, means, marker="o", label=algorithm)
        ax.fill_between(x, lows, highs, alpha=0.18)
    ax.set_xlabel("Environment interaction steps")
    ax.set_ylabel("Mean episode return")
    ax.set_title("Learning curves (nominal evaluation)")
    ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "fig02_learning_curves.png", dpi=300)
    plt.close(fig)


def plot_nominal_distributions(seed_metrics: pd.DataFrame, out_dir: Path) -> None:
    nominal = seed_metrics[seed_metrics["scenario"] == "nominal"]
    if nominal.empty:
        return
    metrics = ["episode_reward", "mean_forward_speed_m_s", "cost_of_transport"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, metric in zip(axes, metrics):
        groups = [nominal.loc[nominal.algorithm == alg, metric].dropna().to_numpy() for alg in ["PPO", "SAC"]]
        ax.boxplot(groups, labels=["PPO", "SAC"], showmeans=True)
        ax.set_title(METRICS[metric]); ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Nominal-condition policy performance across training seeds")
    fig.tight_layout()
    fig.savefig(out_dir / "fig03_nominal_distributions.png", dpi=300)
    plt.close(fig)


def plot_robustness_heatmap(seed_metrics: pd.DataFrame, out_dir: Path) -> None:
    if seed_metrics.empty:
        return
    table = seed_metrics.groupby(["scenario", "algorithm"])["survived_horizon"].mean().unstack("algorithm")
    fig, ax = plt.subplots(figsize=(7.5, max(3.8, 0.55 * len(table))))
    image = ax.imshow(table.to_numpy(dtype=float), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(table.columns)), labels=list(table.columns))
    ax.set_yticks(range(len(table.index)), labels=list(table.index))
    ax.set_title("Survival rate under nominal and perturbed dynamics")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            ax.text(j, i, f"{value:.2f}" if pd.notna(value) else "NA", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Survival rate")
    fig.tight_layout(); fig.savefig(out_dir / "fig04_robustness_heatmap.png", dpi=300)
    plt.close(fig)


def plot_energy_tradeoff(seed_metrics: pd.DataFrame, out_dir: Path) -> None:
    nominal = seed_metrics[seed_metrics["scenario"] == "nominal"]
    if nominal.empty:
        return
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for algorithm, group in nominal.groupby("algorithm"):
        ax.scatter(group["mean_forward_speed_m_s"], group["cost_of_transport"], label=algorithm, alpha=0.8)
    ax.set_xlabel("Mean forward speed (m/s)")
    ax.set_ylabel("Cost of transport")
    ax.set_title("Locomotion speed–mechanical-work trade-off")
    ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "fig05_speed_vs_cost_of_transport.png", dpi=300)
    plt.close(fig)


def plot_training_time(metadata: pd.DataFrame, out_dir: Path) -> None:
    if metadata.empty or "estimated_training_seconds_excluding_checkpoint_evaluations" not in metadata:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for algorithm, group in metadata.groupby("algorithm"):
        ax.scatter(group["training_seed"], group["estimated_training_seconds_excluding_checkpoint_evaluations"], label=algorithm)
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Training wall-clock time (s; checkpoint evaluation excluded)")
    ax.set_title("Computational cost across independent training runs")
    ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "fig07_training_time.png", dpi=300)
    plt.close(fig)


def plot_robustness_degradation(seed_metrics: pd.DataFrame, out_dir: Path) -> None:
    if seed_metrics.empty:
        return
    rows = []
    for algorithm, group in seed_metrics.groupby("algorithm"):
        nominal = group[group.scenario == "nominal"].set_index("training_seed")
        for scenario in sorted(group.scenario.unique()):
            if scenario == "nominal":
                continue
            test = group[group.scenario == scenario].set_index("training_seed")
            common = nominal.index.intersection(test.index)
            if len(common) == 0:
                continue
            base = nominal.loc[common, "episode_reward"].replace(0, np.nan)
            relative = 100.0 * test.loc[common, "episode_reward"] / base
            for seed, value in relative.items():
                rows.append({"algorithm": algorithm, "scenario": scenario, "training_seed": int(seed), "retained_return_pct": float(value)})
    if not rows:
        return
    data = pd.DataFrame(rows)
    scenarios = sorted(data.scenario.unique())
    x = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    width = 0.36
    for offset, algorithm in enumerate(["PPO", "SAC"]):
        means, lower, upper = [], [], []
        for scenario in scenarios:
            values = data.loc[
                (data.algorithm == algorithm) & (data.scenario == scenario),
                "retained_return_pct",
            ].to_numpy(dtype=float)
            mean = float(np.mean(values)) if len(values) else float("nan")
            lo, hi = bootstrap_mean_ci(values, seed=700 + offset * 100 + len(means))
            means.append(mean); lower.append(mean - lo); upper.append(hi - mean)
        positions = x + (offset - 0.5) * width
        ax.bar(positions, means, width=width, label=algorithm)
        lower_bounds = np.asarray(means, dtype=float) - np.asarray(lower, dtype=float)
        upper_bounds = np.asarray(means, dtype=float) + np.asarray(upper, dtype=float)
        ax.vlines(positions, lower_bounds, upper_bounds, linewidth=1)
        cap = width * 0.18
        ax.hlines(lower_bounds, positions - cap, positions + cap, linewidth=1)
        ax.hlines(upper_bounds, positions - cap, positions + cap, linewidth=1)
    ax.axhline(100.0, linestyle="--", linewidth=1)
    ax.set_xticks(x, labels=scenarios, rotation=25, ha="right")
    ax.set_ylabel("Return retained relative to nominal (%)")
    ax.set_title("Performance degradation under perturbed conditions")
    ax.grid(axis="y", alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "fig06_robustness_degradation.png", dpi=300)
    plt.close(fig)
