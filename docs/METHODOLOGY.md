# Methodology and metric audit

## Research question

Under a fixed Humanoid-v4 task, equal environment-interaction budgets, a shared MLP width and activation, and a common evaluation seed set, how do PPO and SAC compare in episode return, maximum forward displacement, episode duration, learning trajectory, and training wall-clock time?

## Scope

The benchmark is simulation-only. It does not include physical humanoid hardware, domain randomization, disturbances, terrain variation, perception, navigation, sim-to-real transfer, or defense-specific operational scenarios. Conclusions must remain within the Humanoid-v4 task.

## Historical implementation audit

The predecessor script used one run per algorithm and inherited each algorithm's Stable-Baselines3 default network architecture and activation. The original article described these as the same architecture, which was not configured explicitly. The original Python code measured X using MuJoCo `data.qpos[0]`; a pseudocode listing in the manuscript instead used `obs[0]`, which is not the torso X coordinate in the default Humanoid-v4 observation. The predecessor's evaluation callback used three deterministic episodes per checkpoint every 5,000 timesteps. No per-episode CSV, training seeds, software versions, or hardware metadata were preserved in the supplied repository.

## Revised protocol

- Environment: `Humanoid-v4`, pinned through Gymnasium 0.29.1 and MuJoCo 2.3.7.
- Training budget: 1,000,000 environment steps per algorithm and seed.
- Training seeds: 0, 1, 2, 3, and 4, paired across algorithms.
- Evaluation: deterministic actions, common reset seeds, five episodes every 50,000 training steps, and 20 final evaluation episodes.
- Network: actor and critic/value hidden layers of 256 and 256 units, `Tanh` activation, explicitly set for both methods.
- PPO parameters: learning rate 3e-4, rollout length 2,048, minibatch 256, 10 epochs, gamma 0.99, GAE lambda 0.95, clipping 0.2, entropy coefficient 0, value coefficient 0.5, max gradient norm 0.5.
- SAC parameters: learning rate 3e-4, replay buffer 1,000,000, learning starts 10,000, minibatch 256, tau 0.005, gamma 0.99, train frequency 1, gradient steps 1, automatic entropy coefficient and automatic target entropy.
- Device: CPU by default; the same device must be used for all runs in one comparison. Metadata records software versions and CUDA availability.

The methods retain algorithm-specific update schedules and objectives. The shared network architecture controls one important confound but does not make all training computations identical.

## Metrics

- Episode return: sum of the environment reward over the episode.
- Maximum forward displacement: `max(0, max_t x_t - x_0)`, where X is the torso free-joint coordinate `env.unwrapped.data.qpos[0]`, read consistently after reset and after every step. The separate `info['x_position']` value is center-of-mass X and is not mixed into this torso-root metric.
- Episode length: number of environment steps until termination or truncation.
- Timing: the metadata separates the full `model.learn` wall-clock interval, time spent in periodic evaluation callbacks, estimated training time excluding those callbacks, and final evaluation time; hardware and software context are saved.

## Statistical unit

Episodes are first averaged within each trained policy. The independent unit for across-run inference is the training seed, not each episode. The analysis reports the mean, standard deviation, median, interquartile range, and percentile-bootstrap 95% confidence interval across seed-level means. Paired SAC-minus-PPO differences are computed on matching training seeds.

## Results status

The new multi-seed protocol and code are provided for execution, but no new full training runs were performed during preparation of this repository because the current authoring runtime did not contain Gymnasium, MuJoCo, or Stable-Baselines3. Only static checks and metric unit tests can be performed here. The old aggregate values remain labelled as historical single-run results.
