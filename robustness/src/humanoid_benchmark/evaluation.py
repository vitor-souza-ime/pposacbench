"""Deterministic episode evaluation with scenario and seed traceability."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .environment import make_env
from .metrics import episode_success

BASE_FIELDS = [
    "algorithm", "training_seed", "scenario", "checkpoint_timesteps",
    "episode_index", "episode_seed", "episode_reward", "terminated", "truncated",
    "survived_horizon",
]


def evaluate_episodes(
    model: Any,
    *,
    algorithm: str,
    training_seed: int,
    checkpoint_timesteps: int,
    scenario: dict,
    n_episodes: int,
    eval_seed_base: int,
    max_episode_steps: int,
) -> list[dict]:
    env = make_env(scenario, max_episode_steps=max_episode_steps)
    records: list[dict] = []
    try:
        for episode_index in range(n_episodes):
            episode_seed = int(eval_seed_base + episode_index)
            observation, _ = env.reset(seed=episode_seed)
            total_reward = 0.0
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _info = env.step(action)
                total_reward += float(reward)
            metrics = env.unwrapped.get_episode_metrics()
            record = {
                "algorithm": algorithm.upper(),
                "training_seed": int(training_seed),
                "scenario": scenario["name"],
                "checkpoint_timesteps": int(checkpoint_timesteps),
                "episode_index": int(episode_index),
                "episode_seed": episode_seed,
                "episode_reward": float(total_reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "survived_horizon": episode_success(terminated, truncated),
            }
            record.update(metrics)
            records.append(record)
    finally:
        env.close()
    return records


def append_records(path: str | Path, records: list[dict]) -> None:
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fields = list(dict.fromkeys(key for record in records for key in record.keys()))
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            existing_fields = next(reader, [])
        fields = existing_fields
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(records)
