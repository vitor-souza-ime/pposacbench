# Changelog

## 1.0.0 – Reproducibility-focused redesign

- Reorganized the predecessor PPO/SAC script into a configurable benchmark package.
- Pinned Gymnasium, MuJoCo, and Stable-Baselines3 versions for the Humanoid-v4 protocol.
- Explicitly matched the PPO and SAC MLP widths and activation function.
- Added paired training seeds, common deterministic evaluation seeds, and episode-level CSV logging.
- Corrected the distance-metric documentation: the benchmark consistently reads torso-root X from MuJoCo `qpos[0]`; it does not interpret `obs[0]` as world X or mix torso-root X with center-of-mass `info["x_position"]`.
- Added run metadata, timing decomposition, failure status capture, seed-level statistics, bootstrap confidence intervals, and paired differences.
- Added unit tests, a Gymnasium smoke test, analysis scripts, and English-language figures.
- Preserved predecessor aggregates separately as legacy single-run observations; no new full training runs are claimed in this release.
