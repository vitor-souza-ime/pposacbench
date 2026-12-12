"""Deterministic, common-seed evaluation for Humanoid-v4."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import numpy as np
import gymnasium as gym

from .config import ENV_ID, EVAL_SEED_BASE
from .metrics import episode_record

FIELDS = [
    "algorithm", "training_seed", "checkpoint_timesteps", "episode_index",
    "episode_seed", "episode_reward", "max_forward_displacement_m",
    "episode_length_steps", "mean_abs_action", "rms_action",
    "mean_action_delta_rms", "terminated", "truncated",
]


def evaluate_policy_episodes(
    model: Any, *, algorithm: str, training_seed: int,
    checkpoint_timesteps: int, n_episodes: int,
    eval_seed_base: int = EVAL_SEED_BASE, env_id: str = ENV_ID,
) -> list[dict]:
    """Evaluate with common reset seeds; measure torso-root X directly."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    env = gym.make(env_id)
    records: list[dict] = []
    try:
        for episode_index in range(n_episodes):
            episode_seed = eval_seed_base + episode_index
            obs, _ = env.reset(seed=episode_seed)
            unwrapped = env.unwrapped
            if not hasattr(unwrapped, "data") or not hasattr(unwrapped.data, "qpos"):
                raise RuntimeError("Expected MuJoCo env.unwrapped.data.qpos")
            initial_x = float(unwrapped.data.qpos[0])
            x_positions: list[float] = []
            actions: list[np.ndarray] = []
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                action_array = np.asarray(action, dtype=float).reshape(-1)
                actions.append(action_array.copy())
                obs, reward, terminated, truncated, _info = env.step(action_array)
                x_positions.append(float(unwrapped.data.qpos[0]))
                total_reward += float(reward)
                length += 1
            records.append(episode_record(
                algorithm=algorithm, training_seed=training_seed,
                checkpoint_timesteps=checkpoint_timesteps,
                episode_index=episode_index, episode_seed=episode_seed,
                episode_reward=total_reward, initial_x=initial_x,
                x_positions=x_positions, actions=np.vstack(actions),
                episode_length=length, terminated=terminated, truncated=truncated,
            ))
    finally:
        env.close()
    return records


def append_records(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(records)
