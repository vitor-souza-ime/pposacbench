# Results provenance and status

## Historical predecessor results

The original manuscript reports these single-run means after 1,000,000 timesteps:

| Algorithm | Mean return | Reported maximum forward displacement | Reported training time |
|---|---:|---:|---:|
| PPO | 543.6 | 0.94 m | 46.3 min |
| SAC | 2472.1 | 4.37 m | 721.7 min |

Both algorithms were reportedly trained for 1,000,000 timesteps. The predecessor callback evaluated three episodes per checkpoint. Because these evaluations occurred inside model.learn, the reported wall-clock time includes periodic evaluation overhead. No episode-level raw CSV, training-seed identifiers, hardware metadata, or pinned software versions were supplied. The original distance baseline was captured on the first post-action step. The revised benchmark uses the reset-state torso-root X coordinate; therefore the old and new displacement values are retained as distinct provenance groups and must not be pooled.

The original episode-length learning-curve image is retained as a historical source figure. Its numeric series was not supplied and is not digitized.

## New replicated benchmark

No new PPO/SAC training results are included in this repository update. The new ten-run protocol and scripts are available, but the full experiment still needs to be executed. Do not describe unit tests, smoke tests, or synthetic plotting fixtures as training experiments. Replace this section only after all ten runs complete and scripts/analyze_results.py generates the analysis files.
