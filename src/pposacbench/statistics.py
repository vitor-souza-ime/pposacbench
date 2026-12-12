"""Seed-level statistics, paired differences, and learning-curve AUC."""
from __future__ import annotations
import numpy as np
import pandas as pd

METRICS = ["episode_reward", "max_forward_displacement_m", "episode_length_steps"]
EFFORT_METRICS = ["mean_abs_action", "rms_action", "mean_action_delta_rms"]
ALL_FINAL_METRICS = METRICS + EFFORT_METRICS


def bootstrap_mean_ci(values, *, confidence: float = 0.95, n_resamples: int = 20_000, seed: int = 2026):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(n_resamples, x.size), replace=True).mean(axis=1)
    alpha = 1.0 - confidence
    return tuple(np.quantile(samples, [alpha / 2, 1 - alpha / 2]).astype(float))


def summarize_final_evaluations(frame: pd.DataFrame):
    required = {"algorithm", "training_seed", *ALL_FINAL_METRICS, "terminated", "truncated"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    per_seed = frame.groupby(["algorithm", "training_seed"], as_index=False)[ALL_FINAL_METRICS + ["terminated", "truncated"]].mean()
    rows = []
    for algorithm, group in per_seed.groupby("algorithm"):
        for metric in ALL_FINAL_METRICS + ["terminated", "truncated"]:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_ci(values, seed=2026 + len(rows))
            rows.append({
                "algorithm": algorithm, "metric": metric,
                "n_training_seeds": int(values.size),
                "mean_of_seed_means": float(np.mean(values)),
                "std_between_seeds": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
                "median_of_seed_means": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "bootstrap_ci95_low": low, "bootstrap_ci95_high": high,
            })
    return per_seed, pd.DataFrame(rows)


def summarize_paired_differences(per_seed: pd.DataFrame):
    rows = []
    for metric in ALL_FINAL_METRICS:
        wide = per_seed.pivot(index="training_seed", columns="algorithm", values=metric)
        if not {"PPO", "SAC"}.issubset(wide.columns):
            continue
        paired = wide[["SAC", "PPO"]].dropna()
        differences = (paired["SAC"] - paired["PPO"]).to_numpy(dtype=float)
        low, high = bootstrap_mean_ci(differences, seed=3026 + len(rows))
        rows.append({
            "metric": metric, "comparison": "SAC_minus_PPO",
            "n_paired_training_seeds": int(len(differences)),
            "mean_paired_difference": float(np.mean(differences)) if len(differences) else float("nan"),
            "std_paired_difference": float(np.std(differences, ddof=1)) if len(differences) > 1 else float("nan"),
            "bootstrap_ci95_low": low, "bootstrap_ci95_high": high,
        })
    return pd.DataFrame(rows)


def summarize_learning_curves(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize checkpoint episodes after averaging within training seed."""
    required = {"algorithm", "training_seed", "checkpoint_timesteps", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    seed_means = frame.groupby(["algorithm", "training_seed", "checkpoint_timesteps"], as_index=False)[METRICS].mean()
    rows = []
    for (algorithm, step), group in seed_means.groupby(["algorithm", "checkpoint_timesteps"]):
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_ci(values, seed=4026 + int(step) + len(rows))
            rows.append({
                "algorithm": algorithm, "checkpoint_timesteps": int(step), "metric": metric,
                "n_training_seeds": int(values.size), "mean": float(np.mean(values)),
                "std_between_seeds": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
                "ci95_low": low, "ci95_high": high,
            })
    return pd.DataFrame(rows)


def compute_learning_curve_auc(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute time-normalized trapezoidal AUC per seed over observed checkpoints."""
    required = {"algorithm", "training_seed", "checkpoint_timesteps", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    seed_means = frame.groupby(["algorithm", "training_seed", "checkpoint_timesteps"], as_index=False)[METRICS].mean()
    rows = []
    for (algorithm, seed), group in seed_means.groupby(["algorithm", "training_seed"]):
        group = group.sort_values("checkpoint_timesteps")
        x = group["checkpoint_timesteps"].to_numpy(dtype=float)
        for metric in METRICS:
            y = group[metric].to_numpy(dtype=float)
            integrate = getattr(np, "trapezoid", np.trapz)
            auc = float(integrate(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y[0])
            rows.append({"algorithm": algorithm, "training_seed": int(seed), "metric": metric,
                         "observed_interval_auc_mean": auc,
                         "first_checkpoint": int(x[0]), "last_checkpoint": int(x[-1])})
    return pd.DataFrame(rows)
