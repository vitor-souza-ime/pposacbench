"""Seed-level statistical analysis and manuscript-ready tables/figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .plotting import (
    plot_energy_tradeoff, plot_learning_curves, plot_nominal_distributions,
    plot_robustness_heatmap, plot_training_time,
)
from .statistics import bootstrap_mean_ci, cohens_dz, exact_paired_permutation_test, holm_adjust

NUMERIC_METRICS = [
    "episode_reward", "episode_length_steps", "episode_duration_s",
    "net_forward_displacement_m", "max_forward_displacement_m",
    "forward_path_length_m", "horizontal_path_length_m", "mean_forward_speed_m_s",
    "max_lateral_deviation_m", "positive_mechanical_work_j",
    "negative_mechanical_work_j", "absolute_mechanical_work_j", "cost_of_transport",
    "mean_absolute_mechanical_power_w", "peak_absolute_mechanical_power_w",
    "mean_absolute_action", "rms_action", "rms_action_rate", "survived_horizon",
]


def _read_all(root: Path, filename: str) -> pd.DataFrame:
    files = sorted(root.glob(f"**/{filename}"))
    frames = [pd.read_csv(path) for path in files if path.stat().st_size > 0]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _check_completeness(
    root: Path, config: dict, final: pd.DataFrame, checkpoints: pd.DataFrame,
    allow_incomplete: bool,
) -> None:
    expected = {(alg, seed) for alg in ("PPO", "SAC") for seed in config["training_seeds"]}
    completed = set()
    for metadata_path in root.glob("**/metadata.json"):
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        model_exists = (metadata_path.parent / "model.zip").exists()
        if meta.get("status") == "completed" and model_exists:
            completed.add((meta.get("algorithm"), int(meta.get("training_seed"))))
    missing_runs = sorted(expected - completed)
    expected_scenarios = {s["name"] for s in config["scenarios"]}
    missing_scenarios = []
    expected_episodes = int(config["final_evaluation_episodes"])
    if not final.empty:
        for algorithm, seed in expected:
            subset = final.loc[(final.algorithm == algorithm) & (final.training_seed == seed)]
            present = set(subset["scenario"].unique())
            absent = sorted(expected_scenarios - present)
            counts = subset.groupby("scenario").size().to_dict()
            wrong_counts = {
                scenario: int(counts.get(scenario, 0)) for scenario in expected_scenarios
                if int(counts.get(scenario, 0)) != expected_episodes
            }
            duplicate_indices = int(subset.duplicated(["scenario", "episode_index"]).sum())
            if absent or wrong_counts or duplicate_indices:
                missing_scenarios.append((algorithm, seed, {
                    "absent": absent, "episode_count_not_equal_expected": wrong_counts,
                    "duplicate_episode_indices": duplicate_indices,
                }))
    else:
        missing_scenarios = [(a, s, sorted(expected_scenarios)) for a, s in expected]
    expected_checkpoints = int(config["total_timesteps"]) // int(config["evaluation_frequency_timesteps"])
    expected_checkpoint_episodes = expected_checkpoints * int(config["checkpoint_evaluation_episodes"])
    missing_checkpoints = []
    for algorithm, seed in expected:
        subset = checkpoints.loc[
            (checkpoints.algorithm == algorithm) & (checkpoints.training_seed == seed)
        ] if not checkpoints.empty else pd.DataFrame()
        duplicate_indices = (
            int(subset.duplicated(["checkpoint_timesteps", "episode_index"]).sum())
            if not subset.empty else 0
        )
        if len(subset) != expected_checkpoint_episodes or duplicate_indices:
            missing_checkpoints.append((algorithm, seed, {
                "records": int(len(subset)), "expected_records": expected_checkpoint_episodes,
                "duplicate_checkpoint_episode_pairs": duplicate_indices,
            }))
    if (missing_runs or missing_scenarios or missing_checkpoints) and not allow_incomplete:
        raise RuntimeError(
            "Manuscript-grade analysis blocked. Missing completed runs: "
            f"{missing_runs}; missing scenario evaluations: {missing_scenarios}; "
            f"missing checkpoint evaluations: {missing_checkpoints}"
        )


def _seed_level(final: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in NUMERIC_METRICS if m in final.columns]
    return final.groupby(["algorithm", "training_seed", "scenario"], as_index=False)[metrics].mean()


def _summary(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (algorithm, scenario), group in seed_metrics.groupby(["algorithm", "scenario"]):
        row = {"algorithm": algorithm, "scenario": scenario, "n_training_seeds": int(group.training_seed.nunique())}
        for metric in [m for m in NUMERIC_METRICS if m in group.columns]:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            lo, hi = bootstrap_mean_ci(values, seed=17 + len(rows))
            row[f"{metric}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            row[f"{metric}_median"] = float(np.median(values)) if len(values) else np.nan
            row[f"{metric}_q25"] = float(np.quantile(values, 0.25)) if len(values) else np.nan
            row[f"{metric}_q75"] = float(np.quantile(values, 0.75)) if len(values) else np.nan
            row[f"{metric}_ci95_low"] = lo
            row[f"{metric}_ci95_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_tests(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [m for m in NUMERIC_METRICS if m in seed_metrics.columns]
    for scenario in sorted(seed_metrics.scenario.unique()):
        subset = seed_metrics[seed_metrics.scenario == scenario]
        for metric in metrics:
            wide = subset.pivot(index="training_seed", columns="algorithm", values=metric).dropna()
            if not {"PPO", "SAC"}.issubset(wide.columns):
                continue
            differences = (wide["SAC"] - wide["PPO"]).to_numpy(dtype=float)
            lo, hi = bootstrap_mean_ci(differences, seed=313 + len(rows))
            rows.append({
                "scenario": scenario, "metric": metric,
                "outcome_role": "primary" if metric == "survived_horizon" else "secondary",
                "n_paired_seeds": len(differences),
                "mean_difference_sac_minus_ppo": float(np.mean(differences)),
                "ci95_low": lo, "ci95_high": hi,
                "cohens_dz": cohens_dz(differences),
                "exact_p_value_two_sided": exact_paired_permutation_test(differences),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["adjusted_p_value"] = np.nan
        result["p_value_adjustment"] = ""
        for _scenario, indices in result.groupby("scenario").groups.items():
            primary = [idx for idx in indices if result.loc[idx, "outcome_role"] == "primary"]
            secondary = [idx for idx in indices if result.loc[idx, "outcome_role"] == "secondary"]
            if primary:
                result.loc[primary, "adjusted_p_value"] = result.loc[primary, "exact_p_value_two_sided"]
                result.loc[primary, "p_value_adjustment"] = "unadjusted prespecified primary outcome"
            if secondary:
                result.loc[secondary, "adjusted_p_value"] = holm_adjust(
                    result.loc[secondary, "exact_p_value_two_sided"].to_numpy()
                )
                result.loc[secondary, "p_value_adjustment"] = "Holm across secondary outcomes within scenario"
    return result


def _metadata_summary(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.glob("**/metadata.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        hw = meta.get("hardware_software", {})
        rows.append({
            "algorithm": meta.get("algorithm"), "training_seed": meta.get("training_seed"),
            "status": meta.get("status"), "device_actual": meta.get("device_actual"),
            "estimated_training_seconds_excluding_checkpoint_evaluations": meta.get("estimated_training_seconds_excluding_checkpoint_evaluations"),
            "final_evaluation_seconds": meta.get("final_evaluation_seconds"),
            "python_version": hw.get("python_version"), "torch_version": hw.get("torch_version"),
            "gymnasium_version": hw.get("gymnasium_version"), "mujoco_version": hw.get("mujoco_version"),
            "stable_baselines3_version": hw.get("stable_baselines3_version"),
            "cpu_model": hw.get("cpu_model"), "cuda_device_name": hw.get("cuda_device_name"),
            "policy_trainable_parameters": meta.get("policy_trainable_parameters"),
            "environment_dimensions": json.dumps(meta.get("environment_dimensions", {}), sort_keys=True),
            "git_commit": meta.get("git_commit"),
        })
    return pd.DataFrame(rows)


def analyze(results_dir: str | Path, output_dir: str | Path, config_path: str | Path, *, allow_incomplete: bool = False) -> Path:
    root = Path(results_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    config = load_config(config_path)
    final = _read_all(root, "evaluation_final.csv")
    checkpoints = _read_all(root, "evaluation_checkpoints.csv")
    _check_completeness(root, config, final, checkpoints, allow_incomplete)
    if final.empty:
        raise RuntimeError("No final evaluation records were found")
    seed_metrics = _seed_level(final)
    summary = _summary(seed_metrics)
    paired = _paired_tests(seed_metrics)
    metadata = _metadata_summary(root)
    algorithm_rows = []
    for algorithm in ("PPO", "SAC"):
        algorithm_rows.append({
            "algorithm": algorithm,
            "hidden_layers": "-".join(str(n) for n in config["hidden_layers"]),
            "activation": config["activation"],
            "initialization": config.get("network_initialization", "framework default"),
            "interaction_budget": config["total_timesteps"],
            **config[algorithm.lower()],
        })
    algorithm_table = pd.DataFrame(algorithm_rows)
    scenario_table = pd.DataFrame(config["scenarios"])
    final.to_csv(out / "episode_level_final_evaluations.csv", index=False)
    checkpoints.to_csv(out / "episode_level_checkpoint_evaluations.csv", index=False)
    seed_metrics.to_csv(out / "seed_level_metrics.csv", index=False)
    summary.to_csv(out / "scenario_summary.csv", index=False)
    paired.to_csv(out / "paired_algorithm_comparisons.csv", index=False)
    metadata.to_csv(out / "run_metadata_summary.csv", index=False)
    algorithm_table.to_csv(out / "table1_algorithm_settings.csv", index=False)
    scenario_table.to_csv(out / "table2_test_scenarios.csv", index=False)
    summary.to_csv(out / "table3_performance_summary.csv", index=False)
    paired.to_csv(out / "table4_paired_comparisons.csv", index=False)
    metadata.to_csv(out / "table5_hardware_software.csv", index=False)
    if not checkpoints.empty:
        plot_learning_curves(checkpoints, figures)
    plot_nominal_distributions(seed_metrics, figures)
    plot_robustness_heatmap(seed_metrics, figures)
    plot_energy_tradeoff(seed_metrics, figures)
    from .plotting import plot_robustness_degradation
    plot_robustness_degradation(seed_metrics, figures)
    plot_training_time(metadata, figures)
    manifest = {
        "analysis_status": "complete" if not allow_incomplete else "debug_incomplete_allowed",
        "results_directory": str(root.resolve()),
        "training_seeds_expected": config["training_seeds"],
        "scenarios_expected": [s["name"] for s in config["scenarios"]],
        "final_episode_records": int(len(final)),
        "checkpoint_episode_records": int(len(checkpoints)),
        "independent_unit": "training_seed; episodes are aggregated within policy before across-seed analysis",
        "mechanical_energy_definition": "integral of positive generalized actuator power; not electrical energy",
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="analysis")
    parser.add_argument("--allow-incomplete", action="store_true", help="Debugging only; output is not manuscript-ready")
    args = parser.parse_args()
    out = analyze(args.results_dir, args.output_dir, args.config, allow_incomplete=args.allow_incomplete)
    print(f"Analysis saved to: {out}")


if __name__ == "__main__":
    main()
