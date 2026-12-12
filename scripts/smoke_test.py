"""Check that Humanoid-v4 exposes the expected observation and X metric."""

import gymnasium as gym


def main():
    env = gym.make("Humanoid-v4")
    try:
        obs, info = env.reset(seed=123)
        assert obs.shape == (376,), f"Expected 376 observations, received {obs.shape}"
        assert env.action_space.shape == (17,), f"Expected 17 actions, received {env.action_space.shape}"
        initial_x = float(env.unwrapped.data.qpos[0])
        _obs, _reward, _terminated, _truncated, step_info = env.step(env.action_space.sample())
        assert isinstance(initial_x, float)
        assert isinstance(float(env.unwrapped.data.qpos[0]), float)
        assert "x_position" in step_info  # COM X, distinct from torso-root qpos[0]
        print({"environment": "Humanoid-v4", "observation_shape": obs.shape, "action_shape": env.action_space.shape, "initial_torso_root_x": initial_x, "torso_root_x_after_step": float(env.unwrapped.data.qpos[0]), "info_com_x_after_step": step_info["x_position"]})
    finally:
        env.close()


if __name__ == "__main__":
    main()
