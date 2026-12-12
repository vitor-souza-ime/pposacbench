"""One-reset/one-step integration check for Gymnasium, MuJoCo, and instrumentation."""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import stable_baselines3

from humanoid_benchmark.environment import make_env


def main() -> None:
    config_path = Path("configs/benchmark.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    nominal = next(s for s in config["scenarios"] if s["name"] == "nominal")
    env = make_env(nominal, max_episode_steps=config["max_episode_steps"])
    try:
        observation, _ = env.reset(seed=1234)
        if observation.shape != (376,):
            raise RuntimeError(f"Expected 376 observations, got {observation.shape}")
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        observation, reward, terminated, truncated, _ = env.step(action)
        metrics = env.unwrapped.get_episode_metrics()
        required = {"positive_mechanical_work_j", "negative_mechanical_work_j", "cost_of_transport"}
        if not required.issubset(metrics):
            raise RuntimeError(f"Missing instrumented metrics: {required - set(metrics)}")
        print(json.dumps({
            "status": "ok", "gymnasium": gymnasium.__version__,
            "mujoco": mujoco.__version__, "stable_baselines3": stable_baselines3.__version__,
            "observation_shape": list(observation.shape),
            "action_shape": list(action.shape), "reward_after_one_step": float(reward),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "mechanical_metrics": metrics,
        }, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
