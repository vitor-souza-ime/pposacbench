"""Metric definitions shared by evaluation, analysis, and tests."""

from __future__ import annotations

from collections.abc import Sequence
import math


def maximum_forward_displacement(initial_x: float, x_positions: Sequence[float]) -> float:
    """Return maximum forward X displacement relative to episode start.

    The Humanoid-v4 observation excludes the torso's X/Y coordinates by
    default. Evaluation therefore reads ``env.unwrapped.data.qpos[0]`` at reset
    and after each action; it never interprets ``obs[0]`` as world X. This keeps
    the new metric consistent with the predecessor's torso-root displacement.
    """
    if not math.isfinite(float(initial_x)):
        raise ValueError("initial_x must be finite")
    if not x_positions:
        raise ValueError("x_positions must contain at least one post-step position")
    values = [float(x) for x in x_positions]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("all x_positions must be finite")
    return max(0.0, max(values) - float(initial_x))


def episode_record(
    *, algorithm: str, training_seed: int, checkpoint_timesteps: int,
    episode_index: int, episode_seed: int, episode_reward: float,
    initial_x: float, x_positions: Sequence[float], episode_length: int,
    terminated: bool, truncated: bool,
) -> dict:
    """Build a validated episode-level record."""
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")
    return {
        "algorithm": algorithm.upper(),
        "training_seed": int(training_seed),
        "checkpoint_timesteps": int(checkpoint_timesteps),
        "episode_index": int(episode_index),
        "episode_seed": int(episode_seed),
        "episode_reward": float(episode_reward),
        "max_forward_displacement_m": maximum_forward_displacement(initial_x, x_positions),
        "episode_length_steps": int(episode_length),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
