import pytest
from pposacbench.metrics import maximum_forward_displacement, episode_record


def test_maximum_forward_displacement_uses_world_x_positions():
    assert maximum_forward_displacement(1.0, [1.2, 1.8, 1.4]) == pytest.approx(0.8)


def test_backward_motion_has_zero_maximum_forward_displacement():
    assert maximum_forward_displacement(2.0, [1.9, 1.7]) == 0.0


def test_missing_positions_are_rejected():
    with pytest.raises(ValueError):
        maximum_forward_displacement(0.0, [])


def test_episode_record_has_required_fields():
    row = episode_record(algorithm="ppo", training_seed=1, checkpoint_timesteps=10000, episode_index=0, episode_seed=100000, episode_reward=12.5, initial_x=0.0, x_positions=[0.1, 0.5], episode_length=2, terminated=True, truncated=False)
    assert row["algorithm"] == "PPO"
    assert row["max_forward_displacement_m"] == pytest.approx(0.5)
    assert row["episode_length_steps"] == 2
