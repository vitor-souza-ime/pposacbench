# Changelog

## 1.0.0 — 2026-12-11

- Added instrumented Humanoid-v4 simulation with substep actuator mechanical-work integration.
- Added eight controlled evaluation scenarios, including friction, mass, actuator-strength, lateral-force, and observation-noise perturbations.
- Added paired PPO/SAC training across ten independent seeds and a matched 1,001,472-step interaction budget.
- Added common deterministic evaluation seeds, episode-level exports, run metadata, and strict completeness checks.
- Added seed-level summaries, paired permutation tests, Holm adjustment, bootstrap confidence intervals, and manuscript-oriented figures/tables.
- Added mathematical formulation, algorithm pseudocode, experimental protocol, and related-work map.
