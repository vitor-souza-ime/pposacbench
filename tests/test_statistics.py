import pandas as pd
from pposacbench.statistics import summarize_final_evaluations, summarize_paired_differences


def test_statistics_use_training_seed_as_unit():
    frame = pd.DataFrame([
        {"algorithm": "PPO", "training_seed": 0, "episode_reward": 10, "max_forward_displacement_m": 1, "episode_length_steps": 100},
        {"algorithm": "PPO", "training_seed": 0, "episode_reward": 12, "max_forward_displacement_m": 3, "episode_length_steps": 120},
        {"algorithm": "PPO", "training_seed": 1, "episode_reward": 20, "max_forward_displacement_m": 2, "episode_length_steps": 200},
        {"algorithm": "SAC", "training_seed": 0, "episode_reward": 15, "max_forward_displacement_m": 2, "episode_length_steps": 150},
        {"algorithm": "SAC", "training_seed": 0, "episode_reward": 17, "max_forward_displacement_m": 4, "episode_length_steps": 170},
        {"algorithm": "SAC", "training_seed": 1, "episode_reward": 25, "max_forward_displacement_m": 3, "episode_length_steps": 250},
    ])
    per_seed, summary = summarize_final_evaluations(frame)
    ppo_seed0 = per_seed[(per_seed.algorithm == "PPO") & (per_seed.training_seed == 0)].iloc[0]
    assert ppo_seed0.episode_reward == 11
    assert ppo_seed0.max_forward_displacement_m == 2
    assert set(summary.n_training_seeds) == {2}
    paired = summarize_paired_differences(per_seed)
    reward_diff = paired[paired.metric == "episode_reward"].iloc[0]
    assert reward_diff.mean_paired_difference == 5
