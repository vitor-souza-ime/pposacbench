"""Verify the pinned Humanoid-v4 API and MuJoCo torso-root coordinate."""
import gymnasium as gym


def main():
    env = gym.make("Humanoid-v4")
    try:
        obs, _ = env.reset(seed=123)
        assert obs.shape == (376,), f"Expected observation shape (376,), got {obs.shape}"
        assert env.action_space.shape == (17,), f"Expected action shape (17,), got {env.action_space.shape}"
        root = env.unwrapped
        x0 = float(root.data.qpos[0])
        _obs, _reward, _terminated, _truncated, info = env.step(env.action_space.sample())
        x1 = float(root.data.qpos[0])
        assert "x_position" in info
        print({"environment": "Humanoid-v4", "observation_shape": obs.shape,
               "action_shape": env.action_space.shape, "torso_root_x_reset": x0,
               "torso_root_x_after_step": x1, "info_center_of_mass_x": info["x_position"]})
    finally:
        env.close()


if __name__ == "__main__":
    main()
