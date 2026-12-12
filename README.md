# PPO-SAC Benchmark for Humanoid-v4

A reproducibility-oriented benchmark framework for comparing Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC) on Gymnasium's `Humanoid-v4` MuJoCo environment.

**Repository:** https://github.com/vitor-souza-ime/pposacbench  
**Predecessor implementation:** https://github.com/vitor-souza-ime/pposac

## What this repository contains

- An explicit, shared neural-network architecture for PPO and SAC (two hidden layers of 256 units, `Tanh` activation).
- A five-seed paired training protocol by default (`0`–`4`), with one million environment steps per run.
- Deterministic evaluation using the same reset-seed sequence for both algorithms.
- Episode-level CSV logs for reward, maximum forward displacement, episode length, termination flags, and evaluation seeds.
- Per-run metadata containing library versions, requested device, hardware platform, hyperparameters, learning-call wall time, checkpoint-evaluation time, estimated training time excluding periodic evaluation, and final-evaluation time.
- Analysis scripts that aggregate episodes within each training seed before computing across-seed statistics and bootstrap confidence intervals.
- English-language figures generated from replicated experiment CSVs.
- A separately identified legacy result set transcribed from the predecessor manuscript. These values are exploratory, single-run results and are not pooled with future replicated runs.

## Important distinction: legacy results vs. replicated benchmark

The original manuscript reports the following means after one million training timesteps:

| Algorithm | Reported mean return | Reported maximum forward displacement | Reported training time |
|---|---:|---:|---:|
| PPO | 543.6 | 0.94 m | 46.3 min |
| SAC | 2472.1 | 4.37 m | 721.7 min |

These are historical, single-training-run figures. The predecessor repository did not include episode-level raw CSV files, multiple training seeds, hardware metadata, or enough information to calculate uncertainty. The figures are retained in `data/legacy/` and `figures/` with this limitation stated explicitly. They are not results from the new multi-seed protocol.

## Environment and metric definition

The benchmark pins Gymnasium 0.29.1 and `Humanoid-v4`. In this version, the default observation omits the torso's world X/Y coordinates. Therefore, the implementation does **not** use `obs[0]` as an X coordinate. It reads the torso free-joint X coordinate consistently from `env.unwrapped.data.qpos[0]` after reset and after every action. This preserves the predecessor's metric. The environment's `info["x_position"]` is a center-of-mass coordinate and is therefore not mixed with torso-root X. Maximum forward displacement is:

\[
D = \max\left(0, \max_t x_t - x_0\right).
\]

Episode return is the sum of rewards until termination or truncation. Episode length is the number of environment steps. The environment's Humanoid-v4 documentation notes that its `contact_cost` term is always zero because of an environment bug; this is documented in the manuscript and is not interpreted as a measured zero-contact physical result.

## Installation

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/vitor-souza-ime/pposacbench.git
cd pposacbench
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Quick environment check

```bash
python scripts/smoke_test.py
```

Expected checks: `Humanoid-v4`, observation shape `(376,)`, action shape `(17,)`, the MuJoCo torso-root X coordinate, and the separate center-of-mass `x_position` information field. If this fails, do not run the benchmark until the pinned environment is installed correctly.

## Run the benchmark

The default experiment is five training seeds for each algorithm, one million timesteps per run, evaluation every 50,000 timesteps, five episodes at each checkpoint, and 20 episodes for each final policy evaluation.

```bash
python scripts/run_benchmark.py
```

To run a small software smoke test (not a publishable experiment):

```bash
python scripts/run_benchmark.py --seeds 0 --algorithms ppo --timesteps 2000
```

A short smoke test only verifies the execution path; do not report it as a scientific result.

To select a device explicitly:

```bash
python scripts/run_benchmark.py --device cpu
```

Use the same device and software stack for every PPO and SAC run in a comparison. The selected device and available CUDA device are recorded in `metadata.json`.

## Analyze results

After all planned runs finish:

```bash
python scripts/analyze_results.py
```

The script writes:

- `results/analysis/final_metrics_by_seed.csv`
- `results/analysis/summary_by_algorithm.csv`
- `results/analysis/paired_differences.csv`
- `results/analysis/all_checkpoint_evaluations.csv`
- `results/analysis/figures/*.png`

The analysis first averages final evaluation episodes within each training seed. The reported across-run summaries then use independent training-seed means as the statistical units. Percentile bootstrap 95% confidence intervals are calculated across training seeds. Paired differences are calculated only for matching seed identifiers. With five seeds, intervals should still be interpreted cautiously; no claim of statistical significance is made solely from interval overlap.

## Directory structure

```text
pposacbench/
├── configs/benchmark.json
├── data/legacy/legacy_single_run_summary.csv
├── docs/
├── figures/
├── scripts/
├── src/pposacbench/
├── tests/
├── requirements.txt
└── README.md
```

## Manuscripts

The anonymized Portuguese and English DOCX manuscripts are supplied separately from this code repository. They are not committed here to preserve double-blind review.

## Tests

```bash
pytest -q
```

The included unit tests validate metric calculations, seed-level aggregation, and paired differences. They do not replace a MuJoCo runtime smoke test or full training runs.

## Reproducibility and reporting rules

1. Do not mix legacy results with new replicated runs.
2. Do not omit failed runs; report failures and reasons.
3. Keep the same training seed set, evaluation seeds, environment version, network architecture, and device across algorithms.
4. Report the separated timing fields from each run's metadata; do not infer training time from timesteps.
5. Report all seed-level values, not only the best seed.
6. Do not claim sim-to-real transfer, hardware validation, operational readiness, or defense performance: this benchmark is simulation-only.
7. Keep raw CSV files and metadata with the submitted artifact.

## Citation

If you use the benchmark software, cite the manuscript associated with this repository and the Stable-Baselines3, Gymnasium, and MuJoCo references listed in the manuscript.

## License

MIT. See `LICENSE`.
