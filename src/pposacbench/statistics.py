"""Seed-level descriptive statistics and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["episode_reward", "max_forward_displacement_m", "episode_length_steps"]


def bootstrap_mean_ci(values, *, confidence: float = 0.95, n_resamples: int = 20_000, seed: int = 2026):
    """Percentile bootstrap CI for the mean of independent training-seed means."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (float("nan"), float("nan"))
    if x.size == 1:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(n_resamples, x.size), replace=True).mean(axis=1)
    alpha = 1.0 - confidence
    return tuple(np.quantile(samples, [alpha / 2, 1 - alpha / 2]).astype(float))


def summarize_final_evaluations(frame: pd.DataFrame):
    """Aggregate episodes within seed first, then summarize across seeds."""
    required = {"algorithm", "training_seed", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    per_seed = frame.groupby(["algorithm", "training_seed"], as_index=False)[METRICS].mean()
    rows = []
    for algorithm, group in per_seed.groupby("algorithm"):
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_ci(values)
            rows.append({
                "algorithm": algorithm,
                "metric": metric,
                "n_training_seeds": int(values.size),
                "mean_of_seed_means": float(np.mean(values)),
                "std_between_seeds": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
                "median_of_seed_means": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
            })
    return per_seed, pd.DataFrame(rows)


def summarize_paired_differences(per_seed: pd.DataFrame):
    """Return paired SAC-minus-PPO differences across matched training seeds."""
    rows = []
    for metric in METRICS:
        wide = per_seed.pivot(index="training_seed", columns="algorithm", values=metric)
        if not {"PPO", "SAC"}.issubset(wide.columns):
            continue
        paired = wide[["SAC", "PPO"]].dropna()
        differences = (paired["SAC"] - paired["PPO"]).to_numpy(dtype=float)
        low, high = bootstrap_mean_ci(differences, seed=2026)
        rows.append({
            "metric": metric,
            "comparison": "SAC_minus_PPO",
            "n_paired_training_seeds": int(len(differences)),
            "mean_paired_difference": float(np.mean(differences)) if len(differences) else float("nan"),
            "std_paired_difference": float(np.std(differences, ddof=1)) if len(differences) > 1 else float("nan"),
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
        })
    return pd.DataFrame(rows)
