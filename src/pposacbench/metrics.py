"""Validated episode-level metrics."""
from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np


def maximum_forward_displacement(initial_x: float, x_positions: Sequence[float]) -> float:
    """Maximum positive torso-root X displacement from the reset position."""
    if not math.isfinite(float(initial_x)):
        raise ValueError("initial_x must be finite")
    values = np.asarray(x_positions, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("x_positions must contain at least one post-step position")
    if not np.isfinite(values).all():
        raise ValueError("all x_positions must be finite")
    return float(max(0.0, np.max(values) - float(initial_x)))


def action_effort_metrics(actions: Sequence[Sequence[float]]) -> dict[str, float]:
    """Action-space command magnitude/variation proxies, not physical energy."""
    values = np.asarray(actions, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("actions must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError("actions must be finite")
    delta = np.diff(values, axis=0)
    return {
        "mean_abs_action": float(np.mean(np.abs(values))),
        "rms_action": float(np.sqrt(np.mean(np.square(values)))),
        "mean_action_delta_rms": float(np.sqrt(np.mean(np.square(delta)))) if delta.size else 0.0,
    }


def episode_record(
    *, algorithm: str, training_seed: int, checkpoint_timesteps: int,
    episode_index: int, episode_seed: int, episode_reward: float,
    initial_x: float, x_positions: Sequence[float], actions: Sequence[Sequence[float]],
    episode_length: int, terminated: bool, truncated: bool,
) -> dict:
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")
    effort = action_effort_metrics(actions)
    return {
        "algorithm": algorithm.upper(),
        "training_seed": int(training_seed),
        "checkpoint_timesteps": int(checkpoint_timesteps),
        "episode_index": int(episode_index),
        "episode_seed": int(episode_seed),
        "episode_reward": float(episode_reward),
        "max_forward_displacement_m": maximum_forward_displacement(initial_x, x_positions),
        "episode_length_steps": int(episode_length),
        **effort,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
