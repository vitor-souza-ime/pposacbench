# Full experiment protocol

## Required runs

- Algorithms: PPO and SAC.
- Training seeds: 0, 1, 2, 3, and 4, paired across algorithms.
- Runs: ten complete training runs in total.
- Environment: Gymnasium Humanoid-v4 using the pinned versions in requirements.txt.
- Training budget: 1,001,472 environment steps per run. PPO uses 489 complete rollouts of 2,048 steps; SAC uses the same exact interaction count.
- Checkpoint evaluation: every 50,000 steps, five deterministic episodes.
- Final evaluation: 20 deterministic episodes per trained policy.
- Evaluation reset seeds: 100000 + episode_index, shared across algorithms and checkpoints.
- Device: use the same CPU/GPU device for every run; CPU is the default.

## Execution

1. Create a clean Python 3.10–3.12 environment.
2. Install requirements.txt, then run pip install -e . from the repository root.
3. Run python scripts/smoke_test.py.
4. Record machine power settings and ensure no unrelated heavy workloads are running.
5. Run python scripts/run_benchmark.py --device cpu (or choose one fixed supported device for all runs).
6. Verify that all ten runs have metadata.json with status=completed, final CSVs, checkpoint CSVs, and saved model files.
7. Run python scripts/analyze_results.py only when all planned runs are complete.
8. Archive the full results/replicated/ and results/analysis/ directories with the manuscript.

A short run such as --seeds 0 --algorithms ppo --timesteps 2000 is only a software smoke test. It is not publishable experimental evidence. The --allow-incomplete analysis flag is for debugging only and must not be used to create manuscript results.

## Statistical unit

Episodes are first averaged within each trained policy. The independent unit for across-run inference is the training seed, not each episode. Report all five seed-level values, mean, standard deviation, and percentile-bootstrap 95% intervals. Report paired SAC-minus-PPO differences for matched seeds. With five seeds, uncertainty intervals remain imprecise and should be interpreted descriptively; interval overlap is not a significance test.
