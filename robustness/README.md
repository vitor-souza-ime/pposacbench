# Mechanical Work and Robustness in Simulated Humanoid Locomotion

A reproducible experimental framework for comparing Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC) on Gymnasium `Humanoid-v4`. The benchmark measures locomotion performance, survival, actuator mechanical work, cost of transport, robustness to controlled physical/perceptual perturbations, and computational cost.

## Research scope

The policies are trained in the nominal environment. Each trained policy is then evaluated with deterministic actions under a shared set of initial-condition seeds in the following scenarios:

1. Nominal dynamics.
2. Reduced ground friction.
3. Increased ground friction.
4. Increased body mass and inertia.
5. Reduced actuator transmission strength.
6. A moderate lateral torso impulse.
7. A severe lateral torso impulse.
8. Additive observation noise.

Mechanical work is estimated from MuJoCo generalized actuator forces and generalized velocities. This is a mechanical simulation metric; it is not electrical energy consumption.

## Requirements

- Python 3.10 or 3.11 (Python 3.11 recommended).
- MuJoCo-compatible system dependencies.
- CPU is sufficient for simulation; CUDA may be used for neural-network updates. The same device must be used for all compared runs and is recorded in the metadata.

Install the pinned environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

If the installed PyTorch wheel does not match the local CUDA installation, replace it with the appropriate PyTorch 2.2.x build from the official PyTorch selector after installing the requirements and before training. The selected build is recorded in each run's metadata.

## Run the complete experiment

The default protocol uses ten paired training seeds, 1,001,472 environment steps per policy, periodic nominal evaluations, and final evaluation across all scenarios.

```bash
python scripts/run_experiments.py --config configs/benchmark.json
```

First verify the installed simulator and metric instrumentation:

```bash
python scripts/validate_installation.py
```

For a short pipeline check (not manuscript data), use a separate output directory so that pilot files cannot block the full runs:

```bash
python scripts/run_experiments.py --config configs/benchmark.json --seeds 0 --timesteps 12288 --eval-freq 4096 --checkpoint-episodes 1 --final-episodes 2 --output-dir results_pilot
```

Do not use pilot or incomplete runs as scientific results. Each completed run is stored under `results/` with its model, episode-level CSV files, and `metadata.json`.

## Analyze results

After all planned runs have completed:

```bash
python scripts/analyze_results.py --config configs/benchmark.json --results-dir results --output-dir analysis
```

The analysis checks run completeness before producing manuscript tables and figures. It aggregates episodes within each trained policy first; the training seed, not an individual episode, is the independent unit for across-run inference. Paired PPO–SAC differences are calculated using matching training seeds.

## Main outputs

Each run contains:

- `model.zip`: trained policy.
- `evaluation_checkpoints.csv`: episode-level nominal evaluations during training.
- `evaluation_final.csv`: episode-level evaluations for all test scenarios.
- `metadata.json`: configuration, software versions, hardware, seed, elapsed times, and completion status.

The analysis directory contains seed-level summaries, paired differences, statistical test results, five manuscript tables (`table1_...` through `table5_...`), and publication-quality plots.

## Experimental safeguards

- PPO and SAC receive the same environment-interaction budget, hidden-layer widths, activation function, and standard linear-layer initialization. Their algorithm-specific network roles and update procedures remain distinct and are documented.
- The same evaluation reset seeds are reused for both algorithms and all scenarios.
- Training and evaluation environments are separate.
- A failed or missing run prevents a manuscript-ready analysis unless the explicit debugging-only `--allow-incomplete` option is used.
- Synthetic data are used only in unit tests; they are never included in the experiment results directory.

## Citation and software identity

The repository release tag and Git commit should be recorded in the final manuscript. The software version and full configuration are embedded in every run's metadata.

## Hosted execution
The repository workflow executes 20 independent CPU jobs using the pinned protocol after a simulator integration check. Outputs are uploaded as GitHub Actions artifacts; no manuscript results are available unless all runs and the strict analysis succeed. Hosted CPU timing may vary across VM hosts.
