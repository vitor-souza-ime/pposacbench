# Figures

All titles, axis labels, legends, and annotations are in English.

## Historical figures (single-run predecessor data)

- legacy_reward_comparison.svg: reported final return (PPO 543.6; SAC 2472.1).
- legacy_forward_displacement.svg: reported forward displacement (PPO 0.94 m; SAC 4.37 m).
- legacy_training_time_comparison.svg: reported training time (PPO 46.3 min; SAC 721.7 min).
- legacy_episode_length_learning_curve.jpg: original predecessor plot. The numeric series was not supplied and is not digitized.

The legacy comparison plots are derived from one training run per algorithm. They contain no uncertainty estimates and must not be represented as multi-seed results. Run scripts/create_legacy_figures.py to regenerate PNG and SVG versions.

## Methodological schematics

- ppo_sac_method_architecture.svg: conceptual distinction between on-policy PPO and off-policy SAC plus common evaluation. Not experimental data.
- benchmark_workflow.svg: revised reproducibility workflow. Not experimental data.

Run scripts/create_legacy_figures.py to regenerate high-resolution PNG and vector SVG versions of the legacy plots and schematics.

## New experiment figures

After all ten runs complete, python scripts/analyze_results.py generates the expanded figure suite under results/analysis/figures/. These figures are derived only from the new episode-level CSVs. See docs/FIGURE_CATALOG.md.
