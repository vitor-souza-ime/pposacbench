"""Configuration loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {
        "environment", "max_episode_steps", "total_timesteps", "training_seeds",
        "evaluation_seed_base", "evaluation_frequency_timesteps",
        "checkpoint_evaluation_episodes", "final_evaluation_episodes", "device",
        "hidden_layers", "scenarios", "ppo", "sac"
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    if config["environment"] != "Humanoid-v4":
        raise ValueError("This experiment configuration is defined for Humanoid-v4")
    if int(config["max_episode_steps"]) <= 0:
        raise ValueError("max_episode_steps must be positive")
    if int(config["total_timesteps"]) <= 0:
        raise ValueError("total_timesteps must be positive")
    if int(config["evaluation_frequency_timesteps"]) <= 0:
        raise ValueError("evaluation_frequency_timesteps must be positive")
    seeds = config["training_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("training_seeds must be a non-empty list of unique integers")
    if not all(isinstance(seed, int) for seed in seeds):
        raise ValueError("training_seeds must contain integers")
    if len(config["hidden_layers"]) != 2 or any(int(n) <= 0 for n in config["hidden_layers"]):
        raise ValueError("hidden_layers must contain two positive widths")
    scenario_names = [s.get("name") for s in config["scenarios"]]
    if not scenario_names or len(scenario_names) != len(set(scenario_names)):
        raise ValueError("scenarios must have unique non-empty names")
    if "nominal" not in scenario_names:
        raise ValueError("A nominal scenario is required")
    if not {"ppo", "sac"}.issubset(config.keys()):
        raise ValueError("Configuration must define both PPO and SAC hyperparameters")
    if int(config["total_timesteps"]) % int(config["ppo"]["n_steps"]) != 0:
        raise ValueError("total_timesteps must be divisible by PPO n_steps")
