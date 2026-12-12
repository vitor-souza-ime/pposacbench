import pandas as pd
import pytest
from pposacbench.statistics import summarize_final_evaluations, summarize_paired_differences, summarize_learning_curves, compute_learning_curve_auc


def _frame():
    rows = []
    for alg, offset in [("PPO", 0.0), ("SAC", 5.0)]:
        for seed in [0, 1]:
            for ep in [0, 1]:
                rows.append({"algorithm": alg, "training_seed": seed, "episode_index": ep,
                    "episode_reward": 10 + seed + offset + ep, "max_forward_displacement_m": 1 + seed + ep,
                    "episode_length_steps": 100 + 10*seed + ep, "mean_abs_action": 0.2,
                    "rms_action": 0.3, "mean_action_delta_rms": 0.1,
                    "terminated": ep == 0, "truncated": ep == 1})
    return pd.DataFrame(rows)


def test_statistics_aggregate_episodes_within_seed():
    per_seed, summary = summarize_final_evaluations(_frame())
    ppo0 = per_seed[(per_seed.algorithm == "PPO") & (per_seed.training_seed == 0)].iloc[0]
    assert ppo0.episode_reward == pytest.approx(10.5)
    assert set(summary.n_training_seeds) == {2}
    paired = summarize_paired_differences(per_seed)
    reward = paired[paired.metric == "episode_reward"].iloc[0]
    assert reward.mean_paired_difference == pytest.approx(5.0)


def test_learning_curve_summary_and_auc():
    frame = pd.concat([_frame().assign(checkpoint_timesteps=100), _frame().assign(checkpoint_timesteps=200)], ignore_index=True)
    curve = summarize_learning_curves(frame)
    assert len(curve) == 12
    auc = compute_learning_curve_auc(frame)
    assert len(auc) == 4 * 3
    assert (auc.observed_interval_auc_mean > 0).all()
