# Results and provenance

## Legacy single-run results

The values below were reported in the predecessor manuscript and were transcribed into `data/legacy/legacy_single_run_summary.csv`.

| Algorithm | Mean episode return | Maximum forward displacement | Training time |
|---|---:|---:|---:|
| PPO | 543.6 | 0.94 m | 46.3 min |
| SAC | 2472.1 | 4.37 m | 721.7 min |

Both algorithms were reportedly trained for 1,000,000 timesteps. The predecessor callback evaluated three episodes per checkpoint. The supplied source did not contain raw episode records, training seed identifiers, hardware metadata, or package versions. Consequently, no variance, standard deviation, confidence interval, significance test, or seed-level distribution can be reconstructed from these means.

The episode-length learning-curve image is retained as a source figure. Its underlying numeric series was not supplied and must not be digitized or treated as raw data without a documented extraction procedure.

## New replicated results

No new PPO/SAC training results are included yet. Run the protocol in `EXPERIMENT_PROTOCOL.md` and regenerate the analysis before replacing this section with replicated results.
