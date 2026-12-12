"""Deterministic, seed-controlled evaluation for Humanoid-v4."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import gymnasium as gym

from .config import ENV_ID, EVAL_SEED_BASE
from .metrics import episode_record

FIELDS = [
    "algorithm", "training_seed", "checkpoint_timesteps", "episode_index",
    "episode_seed", "episode_reward", "max_forward_displacement_m",
    "episode_length_steps", "terminated", "truncated",
]


def evaluate_policy_episodes(
    model: Any,
    *, algorithm: str,
    training_seed: int,
    checkpoint_timesteps: int,
    n_episodes: int,
    eval_seed_base: int = EVAL_SEED_BASE,
    env_id: str = ENV_ID,
) -> list[dict]:
    """Evaluate a policy on a fixed sequence of reset seeds.

    The same evaluation seed sequence is reused across algorithms and training
    seeds to make comparisons less sensitive to different initial conditions.
    X is read consistently from MuJoCo qpos[0] both after reset and after every
    action. This is the torso free-joint X coordinate used by the predecessor
    implementation; it is not the center-of-mass X returned in info["x_position"].
    """
    env = gym.make(env_id)
    records: list[dict] = []
    try:
        for episode_index in range(n_episodes):
            episode_seed = eval_seed_base + episode_index
            obs, _reset_info = env.reset(seed=episode_seed)
            unwrapped = env.unwrapped
            if not hasattr(unwrapped, "data") or not hasattr(unwrapped.data, "qpos"):
                raise RuntimeError("Expected a MuJoCo environment exposing unwrapped.data.qpos")
            initial_x = float(unwrapped.data.qpos[0])
            x_positions: list[float] = []
            total_reward = 0.0
            length = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _state = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _info = env.step(action)
                # Keep the metric internally consistent: qpos[0] is torso-root X.
                # The default Humanoid-v4 observation excludes world X/Y, so obs[0]
                # must never be interpreted as X. info["x_position"] is COM X.
                x_positions.append(float(unwrapped.data.qpos[0]))
                total_reward += float(reward)
                length += 1

            records.append(episode_record(
                algorithm=algorithm,
                training_seed=training_seed,
                checkpoint_timesteps=checkpoint_timesteps,
                episode_index=episode_index,
                episode_seed=episode_seed,
                episode_reward=total_reward,
                initial_x=initial_x,
                x_positions=x_positions,
                episode_length=length,
                terminated=terminated,
                truncated=truncated,
            ))
    finally:
        env.close()
    return records


def append_records(path: str | Path, records: list[dict]) -> None:
    """Append records to a CSV, writing the header only once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(records)
