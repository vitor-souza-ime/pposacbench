# Experimental protocol

## Research question

How do PPO and SAC differ in locomotion performance, mechanical-work requirements, and robustness when trained under the same nominal Humanoid-v4 interaction budget and evaluated under controlled changes to physical and perceptual conditions?

## Experimental units and training budget

The independent experimental unit is one independently trained policy. Ten training seeds (0–9) are used for each algorithm, paired by seed. Each policy receives 1,001,472 environment interactions. This budget is divisible by PPO's rollout length of 2,048 steps (489 complete rollouts). SAC receives the same number of transitions. The total number of training runs is twenty.

The algorithms are trained in the nominal environment. Local sequential execution alternates order across seeds. Hosted CI execution instead uses separate CPU jobs for each policy and records hardware identifiers; wall-clock comparisons across different VM CPU models are descriptive and must not be treated as controlled timing comparisons.

## Network controls and algorithm-specific settings

Both algorithms use two hidden layers of 256 units with Tanh activation. PPO orthogonal initialization is disabled so that its linear layers use the standard PyTorch initialization used by the SAC networks. PPO uses separate policy and value networks. SAC uses a stochastic actor and two Q critics. These network roles cannot be made identical without changing the algorithms; the study therefore controls hidden widths and activation, while explicitly retaining and documenting algorithm-specific update structures.

Hyperparameters are stored in `configs/benchmark.json` and copied into each run's metadata. PPO uses 2,048-step rollouts, minibatches of 256, and ten optimization epochs per rollout. SAC uses a replay buffer of one million transitions, a batch size of 256, and one gradient step per environment interaction after the warm-up period.

## Evaluation

Checkpoint evaluation is performed every 100,000 training steps using three deterministic episodes in the nominal scenario. Final evaluation uses twenty deterministic episodes per scenario. Evaluation reset seeds are shared across algorithms and scenarios (`100000 + episode_index`). Training and evaluation environments are separate.

## Test scenarios

- `nominal`: Humanoid-v4 dynamics with explicit floor contact priority. Floor priority is higher than robot geom priority in every scenario, ensuring the floor friction coefficients determine ground contacts rather than the equal-priority maximum rule.
- `low_friction`: all floor friction coefficients scaled by 0.5.
- `high_friction`: all floor friction coefficients scaled by 1.5.
- `increased_mass`: non-world body masses and inertias scaled by 1.10.
- `weak_actuators`: actuator transmission gear scaled by 0.80.
- `lateral_push`: a 150 N lateral torso force applied for 0.05 s beginning at 2.0 s; direction is randomized by the episode seed and paired across algorithms.
- `severe_lateral_push`: a 300 N lateral torso force applied for 0.10 s beginning at 2.0 s; direction is randomized by the episode seed and paired across algorithms.
- `observation_noise`: independent zero-mean Gaussian observation noise with standard deviation 0.01.

Policies are not retrained for each perturbation. This evaluates out-of-condition robustness of policies learned under nominal dynamics.

## Outcomes

Primary robustness outcome: probability of surviving to the 1,000-step time limit without an unhealthy-state termination.

Secondary outcomes: cumulative return, episode duration, net and maximum forward displacement, forward path length, mean forward speed, maximum lateral deviation, positive actuator mechanical work, absolute actuator mechanical work, cost of transport, action magnitude, action variation, and training wall-clock time.

Mechanical power is computed as `qfrc_actuator · qvel` at every MuJoCo physics substep. Positive and negative mechanical work are integrated separately; absolute work is also reported. Positive mechanical work is the time integral of the positive part of that net generalized power; simultaneous positive and negative joint powers may cancel, so this is not the sum of positive work of individual actuators. Cost of transport is positive mechanical work divided by `m g d`, where `d` is the horizontal path length. These are simulated mechanical quantities and are not measurements of electrical energy.

## Statistical analysis

Episodes are first averaged within each trained policy. Across-run estimates therefore use ten seed-level values per algorithm and scenario, not the larger episode count as if episodes were independent training runs. Report means, standard deviations, medians, interquartile ranges, and percentile-bootstrap 95% confidence intervals. Paired SAC-minus-PPO differences use matching training seeds. Exact paired sign-flip permutation tests and Holm adjustment across secondary outcomes within each scenario are exported; survival to the time limit is the prespecified primary robustness outcome. Confidence-interval overlap is not treated as a significance test.

## Data integrity

Each run must contain a completed metadata record, a saved model, checkpoint episode records, and final episode records for every scenario. The analysis script blocks manuscript-grade output if any planned run or scenario is missing. Pilot runs and synthetic test fixtures must never be included in scientific results.
