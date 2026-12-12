"""Physical and episode-level metrics; this module has no simulator dependency."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def maximum_forward_displacement(initial_x: float, x_positions: Sequence[float]) -> float:
    if not math.isfinite(float(initial_x)):
        raise ValueError("initial_x must be finite")
    values = np.asarray(x_positions, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("x_positions must be a non-empty finite sequence")
    return float(max(0.0, np.max(values) - float(initial_x)))


def horizontal_path_length(x_positions: Sequence[float], y_positions: Sequence[float]) -> float:
    x = np.asarray(x_positions, dtype=float)
    y = np.asarray(y_positions, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("x_positions and y_positions must have equal length >= 2")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("positions must be finite")
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def energy_metrics(
    power_samples_w: Sequence[float],
    *,
    dt_s: float,
    total_mass_kg: float,
    horizontal_distance_m: float,
    gravity_m_s2: float = 9.81,
) -> dict[str, float]:
    """Integrate actuator mechanical power and calculate positive-work CoT.

    Power is generalized actuator power, tau_actuator dot q_velocity. The
    resulting work is mechanical work in the simulator, not electrical energy.
    """
    power = np.asarray(power_samples_w, dtype=float)
    if power.size == 0 or not np.isfinite(power).all():
        raise ValueError("power_samples_w must be a non-empty finite sequence")
    if dt_s <= 0 or total_mass_kg <= 0 or gravity_m_s2 <= 0:
        raise ValueError("dt_s, total_mass_kg, and gravity_m_s2 must be positive")
    positive_work = float(np.maximum(power, 0.0).sum() * dt_s)
    negative_work = float(np.maximum(-power, 0.0).sum() * dt_s)
    absolute_work = float(np.abs(power).sum() * dt_s)
    cot = (
        positive_work / (total_mass_kg * gravity_m_s2 * horizontal_distance_m)
        if horizontal_distance_m > 0 else float("nan")
    )
    return {
        "positive_mechanical_work_j": positive_work,
        "negative_mechanical_work_j": negative_work,
        "absolute_mechanical_work_j": absolute_work,
        "cost_of_transport": float(cot),
        "mean_absolute_mechanical_power_w": float(np.abs(power).mean()),
        "peak_absolute_mechanical_power_w": float(np.abs(power).max()),
    }


def episode_success(terminated: bool, truncated: bool) -> bool:
    """A successful survival episode reaches the time limit without termination."""
    return bool(truncated and not terminated)
