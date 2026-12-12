"""Aggregate complete paired runs and generate expanded English figures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from pposacbench.statistics import (
    summarize_final_evaluations, summarize_paired_differences,
    summarize_learning_curves, compute_learning_curve_auc,
)
from pposacbench.plotting import (
    plot_learning_curves, plot_final_seed_distributions, plot_training_times,
    plot_learning_auc, plot_episode_outcomes, plot_control_effort,
    plot_reward_displacement, plot_reward_time_tradeoff, plot_paired_differences,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/replicated")
    parser.add_argument("--output-dir", default="results/analysis")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Allow exploratory analysis of incomplete runs; never use it for the manuscript.")
    args = parser.parse_args()
    root = Path(args.results_dir); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    expected = {(a, s) for a in ["PPO", "SAC"] for s in args.seeds}
    found = set(); metadata_rows = []; final_frames = []; checkpoint_frames = []
    for algorithm in ["ppo", "sac"]:
        for seed in args.seeds:
            run_dir = root / algorithm / f"seed_{seed}"
            meta_path = run_dir / "metadata.json"
            final_path = run_dir / "evaluation_final.csv"
            checkpoint_path = run_dir / "evaluation_checkpoints.csv"
            if not (meta_path.exists() and final_path.exists() and checkpoint_path.exists()):
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") != "completed":
                continue
            found.add((algorithm.upper(), seed))
            metadata_rows.append({
                "algorithm": algorithm.upper(), "training_seed": seed,
                "training_seconds_excluding_evaluations": meta.get("estimated_training_seconds_excluding_checkpoint_evaluations"),
                "periodic_evaluation_seconds": meta.get("checkpoint_evaluation_seconds"),
                "learn_wall_clock_seconds_including_evaluations": meta.get("learn_call_wall_clock_seconds_including_checkpoint_evaluations"),
                "final_evaluation_seconds": meta.get("final_evaluation_seconds"),
                "total_run_wall_clock_seconds": meta.get("total_run_wall_clock_seconds"),
                "device_actual": meta.get("device_actual"),
            })
            final_frames.append(pd.read_csv(final_path))
            checkpoint_frames.append(pd.read_csv(checkpoint_path))
    missing = sorted(expected - found)
    if missing and not args.allow_incomplete:
        raise SystemExit(f"Incomplete benchmark. Missing completed runs: {missing}. Use --allow-incomplete only for exploratory analysis.")
    if not final_frames or not checkpoint_frames:
        raise SystemExit("No complete run CSVs found.")
    if missing:
        print(f"WARNING: exploratory incomplete analysis; missing runs: {missing}")
    final = pd.concat(final_frames, ignore_index=True)
    checkpoints = pd.concat(checkpoint_frames, ignore_index=True)
    metadata = pd.DataFrame(metadata_rows)
    per_seed, summary = summarize_final_evaluations(final)
    paired = summarize_paired_differences(per_seed)
    curve_summary = summarize_learning_curves(checkpoints)
    auc = compute_learning_curve_auc(checkpoints)
    per_seed.to_csv(out / "final_metrics_by_seed.csv", index=False)
    summary.to_csv(out / "summary_by_algorithm.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    curve_summary.to_csv(out / "learning_curve_summary.csv", index=False)
    auc.to_csv(out / "learning_curve_auc_by_seed.csv", index=False)
    metadata.to_csv(out / "run_metadata_summary.csv", index=False)
    final.to_csv(out / "all_final_evaluations.csv", index=False)
    checkpoints.to_csv(out / "all_checkpoint_evaluations.csv", index=False)
    figures = out / "figures"
    generated = []
    generated += plot_learning_curves(out / "learning_curve_summary.csv", figures)
    generated += plot_final_seed_distributions(out / "final_metrics_by_seed.csv", out / "summary_by_algorithm.csv", figures)
    generated += [plot_training_times(out / "run_metadata_summary.csv", figures)]
    generated += [plot_learning_auc(out / "learning_curve_auc_by_seed.csv", figures)]
    generated += [plot_episode_outcomes(out / "final_metrics_by_seed.csv", figures)]
    generated += [plot_control_effort(out / "final_metrics_by_seed.csv", figures)]
    generated += [plot_reward_displacement(out / "final_metrics_by_seed.csv", figures)]
    generated += [plot_reward_time_tradeoff(out / "final_metrics_by_seed.csv", out / "run_metadata_summary.csv", figures)]
    generated += plot_paired_differences(out / "final_metrics_by_seed.csv", figures)
    manifest = {
        "analysis_status": "complete" if not missing else "incomplete_exploratory",
        "expected_runs": len(expected), "completed_runs": len(found),
        "missing_runs": [f"{a}:seed_{s}" for a, s in missing],
        "training_seeds": args.seeds, "figure_count": len(generated),
        "warning": "Five seeds provide limited precision; bootstrap intervals are descriptive and are not a standalone significance test.",
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False)); print(f"Generated {len(generated)} figures in {figures}")


if __name__ == "__main__":
    main()
