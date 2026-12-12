# PPO–SAC humanoid research

The active mechanical-work and robustness study is located in [robustness/](robustness/README.md). Its full experimental workflow uses ten paired seeds, eight scenarios, and an exact common training budget. Results are accepted only when all 20 policies complete the protocol.

[Full experiment workflow](https://github.com/vitor-souza-ime/pposacbench/actions/workflows/humanoid-robustness.yml)

---

# PPO-SAC Benchmark for Gymnasium Humanoid-v4

Reproducibility-oriented benchmark software for comparing PPO and SAC in the MuJoCo Humanoid-v4 environment.

- Repository: https://github.com/vitor-souza-ime/pposacbench

## What is included

- Explicit shared MLP layer widths (256–256) and Tanh activation for PPO and SAC.
- Five paired training seeds (0–4), 1,001,472 environment steps per run. PPO uses 489 complete rollouts of 2,048 steps; SAC uses the same exact interaction count.
- Common deterministic evaluation seeds across algorithms and checkpoints.
- Five evaluation episodes every 50,000 steps and 20 final evaluation episodes.
- Episode-level CSV records for return, maximum forward displacement, episode length, termination/truncation, and action-space command statistics.
- Per-run metadata with software versions, device, host information, training/evaluation wall-clock times, and hyperparameters.
- Seed-level statistics, paired differences, bootstrap intervals, learning-curve AUC, and an expanded set of English-language figures.
- A separate legacy-results dataset, not mixed with new replicated runs.

## Historical values are not new results

The predecessor manuscript reported one training run per algorithm: PPO return 543.6, displacement 0.94 m, training time 46.3 min; SAC return 2472.1, displacement 4.37 m, training time 721.7 min. These figures have no episode-level raw data, no independent seeds, and no hardware/software manifest. The new protocol has not yet been fully executed. The legacy values must not be pooled with future replicated results.

## Environment and metric definition

Pinned environment: Gymnasium 0.29.1, MuJoCo 2.3.7, Stable-Baselines3 2.3.2. The default Humanoid-v4 observation has shape (376,); the action space has shape (17,). The observation omits world X/Y, so the benchmark reads torso-root X from env.unwrapped.data.qpos[0]. The metric is max(0, max_t x_t - x_0), where x_0 is read immediately after reset. It is maximum forward displacement, not path length. The old callback set its baseline on the first post-action step, so historical and revised displacement values are not strictly identical by definition.

Action-command metrics summarize values in the environment action space; they are not physical energy measurements or actuator-work estimates.

## Install

Python 3.10–3.12 is recommended.

    git clone https://github.com/vitor-souza-ime/pposacbench.git
    cd pposacbench
    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install -e .

## Smoke test

    python scripts/smoke_test.py
    pytest -q

Unit tests and smoke tests verify software components; they are not full training experiments.

## Run the complete experiment

    python scripts/run_benchmark.py --device cpu

This runs ten jobs: PPO and SAC for seeds 0, 1, 2, 3, and 4. Use the same device and software stack for all runs. Each run writes its own metadata, model, checkpoint CSV, and final-evaluation CSV under results/replicated/.

A short execution such as --seeds 0 --algorithms ppo --timesteps 2000 is only a software smoke test. Do not report it as an experiment.

## Analyze and generate figures

After all ten runs are complete:

    python scripts/analyze_results.py

The script checks that all expected runs are completed. It stops if any are missing. The --allow-incomplete flag is for debugging only and must not be used to produce manuscript results.

Outputs include per-seed metrics, algorithm summaries, paired differences, learning-curve summaries, AUC, run metadata, a manifest, and figures listed in docs/FIGURE_CATALOG.md. All figure text is in English.

## Statistical reporting

Episodes are averaged within each policy; training seeds are the independent statistical units. Report every seed-level value, mean, standard deviation, and percentile-bootstrap 95% interval. Five seeds provide limited precision; do not use interval overlap as a significance test. The normalized AUC covers only the observed checkpoint interval, without inserting an unobserved initial zero.

## Reproducibility rules

1. Do not mix legacy values with new replicated data.
2. Do not omit failed seeds silently.
3. Keep environment version, network architecture, evaluation seeds, and device fixed across compared runs.
4. Keep all per-run metadata and CSVs with the final manuscript.
5. Do not claim hardware validation, sim-to-real transfer, defense readiness, or physical energy measurements.

## License

MIT. See LICENSE.
