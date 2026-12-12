# Figure catalog

All generated figures use English labels and are computed from the actual CSV records in results/replicated/.

1. Three learning curves (episode return, maximum forward displacement, episode length), mean and bootstrap 95% interval across training seeds.
2. Three final seed-distribution plots for the same primary metrics; points represent independent training-seed means.
3. Training wall-clock time across seeds, excluding periodic evaluation time.
4. Observed-interval reward learning-curve AUC by seed; this is not extrapolated beyond observed checkpoints.
5. Final episode termination/truncation rates.
6. RMS action-space command magnitude as a control-effort proxy (not physical energy).
7. Final reward versus maximum forward displacement by seed.
8. Final reward versus training wall-clock time.
9. Three paired-seed difference plots (SAC minus PPO) for the primary metrics.

The scripts do not generate these figures from the legacy single-run summary or from synthetic test fixtures. If the required run files are incomplete, the standard analysis command stops unless the explicit debugging-only --allow-incomplete flag is supplied.
