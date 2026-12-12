"""Aggregate replicated final evaluations and create English figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from pposacbench.statistics import summarize_final_evaluations, summarize_paired_differences
from pposacbench.plotting import plot_final_comparison, plot_learning_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/replicated")
    parser.add_argument("--output-dir", default="results/analysis")
    parser.add_argument("--expected-seeds", type=int, default=5)
    args = parser.parse_args()
    root = Path(args.results_dir)
    final_files = sorted(root.glob("*/seed_*/evaluation_final.csv"))
    if not final_files:
        raise SystemExit("No replicated final_evaluation.csv files found. Run scripts/run_benchmark.py first.")
    frame = pd.concat([pd.read_csv(path) for path in final_files], ignore_index=True)
    observed = frame.groupby("algorithm")["training_seed"].nunique().to_dict()
    for algorithm in ["PPO", "SAC"]:
        count = observed.get(algorithm, 0)
        if count != args.expected_seeds:
            print(f"WARNING: {algorithm} has {count} completed training seeds; expected {args.expected_seeds}. Treat aggregate results as incomplete.")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_seed, summary = summarize_final_evaluations(frame)
    per_seed.to_csv(out / "final_metrics_by_seed.csv", index=False)
    summary.to_csv(out / "summary_by_algorithm.csv", index=False)
    summarize_paired_differences(per_seed).to_csv(out / "paired_differences.csv", index=False)
    checkpoint_files = sorted(root.glob("*/seed_*/evaluation_checkpoints.csv"))
    if checkpoint_files:
        checkpoints = pd.concat([pd.read_csv(path) for path in checkpoint_files], ignore_index=True)
        checkpoints.to_csv(out / "all_checkpoint_evaluations.csv", index=False)
        plot_learning_curves(out / "all_checkpoint_evaluations.csv", out / "figures")
    plot_final_comparison(out / "summary_by_algorithm.csv", out / "figures")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
