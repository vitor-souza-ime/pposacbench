# Algorithm 1 — Paired PPO/SAC locomotion benchmark

**Input:** Humanoid-v4; training seeds `S`; interaction budget `B`; evaluation scenarios `C`; checkpoint interval `f`; common evaluation seed sequence `E`.

1. For each training seed `s` in `S`:
   1. Alternate the execution order of PPO and SAC across paired seeds.
   2. For each algorithm `A` in that order:
      1. Initialize all random-number generators with `s`.
      2. Construct the nominal Humanoid-v4 training environment.
      3. Instantiate `A` with two 256-unit hidden layers and Tanh activation, retaining the algorithm-specific actor, value, and critic structures.
      4. Train for exactly `B` environment interactions.
      5. Every `f` interactions, evaluate the current policy deterministically on the nominal environment using the common evaluation seeds; store every episode.
      6. Save the policy and run metadata, including software versions, hardware, configuration, and elapsed times.
      7. Evaluate the final policy deterministically under every scenario in `C`, reusing the same evaluation seed sequence for PPO and SAC.
      8. Export episode-level outcomes, actuator-work measures, and perturbation metadata to CSV.
2. Verify that all planned algorithm–seed pairs completed and that every final policy was evaluated in every scenario.
3. Aggregate episodes within each trained policy; use training seeds as independent units.
4. Compute descriptive summaries, paired SAC-minus-PPO differences, bootstrap confidence intervals, exact paired sign-flip tests, and Holm-adjusted p-values.
5. Generate figures and tables directly from the exported CSV files.

**Output:** trained policies, episode-level data, run metadata, seed-level summaries, paired comparisons, and figures. The analysis stage refuses to label an incomplete run matrix as manuscript-ready.
