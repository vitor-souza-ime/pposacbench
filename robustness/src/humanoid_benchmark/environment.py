"""Instrumented Humanoid-v4 environment with controlled test perturbations."""

from __future__ import annotations

import numpy as np
import mujoco
from gymnasium.envs.mujoco.humanoid_v4 import HumanoidEnv
from gymnasium.wrappers import TimeLimit


class InstrumentedHumanoidEnv(HumanoidEnv):
    """Humanoid-v4 with actuator-work logging and configurable perturbations."""

    def __init__(self, scenario: dict | None = None, **kwargs):
        self.scenario = dict(scenario or {"name": "nominal"})
        self._baseline_model = None
        self._episode_metrics = {}
        self._x_positions = []
        self._y_positions = []
        self._last_action = None
        self._push_sign = 1.0
        super().__init__(**kwargs)
        self._floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self._torso_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        if self._floor_geom_id < 0:
            raise RuntimeError("Humanoid-v4 model does not expose a geom named 'floor'")
        if self._torso_body_id < 0:
            raise RuntimeError("Humanoid-v4 model does not expose a body named 'torso'")
        self._baseline_model = {
            "body_mass": self.model.body_mass.copy(),
            "body_inertia": self.model.body_inertia.copy(),
            "geom_friction": self.model.geom_friction.copy(),
            "geom_priority": self.model.geom_priority.copy(),
            "actuator_gear": self.model.actuator_gear.copy(),
        }

    def _restore_model_parameters(self) -> None:
        for name, values in self._baseline_model.items():
            getattr(self.model, name)[:] = values

    def _apply_scenario(self) -> None:
        friction_scale = float(self.scenario.get("floor_friction_scale", 1.0))
        mass_scale = float(self.scenario.get("body_mass_scale", 1.0))
        actuator_scale = float(self.scenario.get("actuator_strength_scale", 1.0))
        if friction_scale <= 0 or mass_scale <= 0 or actuator_scale <= 0:
            raise ValueError("Physical perturbation scales must be positive")
        self.model.geom_friction[self._floor_geom_id, :] *= friction_scale
        # MuJoCo uses the maximum friction for equal-priority geoms. Give the
        # floor priority in every scenario so the intended floor coefficient
        # is actually used in ground contacts, including low friction.
        self.model.geom_priority[self._floor_geom_id] = int(np.max(self._baseline_model["geom_priority"])) + 1
        if mass_scale != 1.0:
            self.model.body_mass[1:] *= mass_scale
            self.model.body_inertia[1:, :] *= mass_scale
        self.model.actuator_gear[:, :] *= actuator_scale
        mujoco.mj_setConst(self.model, self.data)

    def _get_obs(self):
        observation = np.asarray(super()._get_obs(), dtype=np.float64)
        noise_std = float(self.scenario.get("observation_noise_std", 0.0))
        if noise_std > 0:
            observation = observation + self.np_random.normal(
                loc=0.0, scale=noise_std, size=observation.shape
            )
        return observation

    def reset(self, *, seed=None, options=None):
        self._restore_model_parameters()
        self._apply_scenario()
        observation, info = super().reset(seed=seed, options=options)
        self._positive_work_j = 0.0
        self._negative_work_j = 0.0
        self._absolute_work_j = 0.0
        self._peak_power_w = 0.0
        self._action_abs_sum = 0.0
        self._action_sq_sum = 0.0
        self._action_rate_sq_sum = 0.0
        self._action_count = 0
        self._last_action = None
        self._x_positions = [float(self.data.qpos[0])]
        self._y_positions = [float(self.data.qpos[1])]
        self._push_sign = -1.0 if self.np_random.random() < 0.5 else 1.0
        return observation, info

    def do_simulation(self, ctrl, n_frames):
        """Step MuJoCo one frame at a time to integrate actuator work accurately."""
        self.data.ctrl[:] = np.asarray(ctrl, dtype=np.float64)
        dt = float(self.model.opt.timestep)
        push_force = float(self.scenario.get("push_force_n", 0.0))
        push_start = float(self.scenario.get("push_start_s", 2.0))
        push_duration = float(self.scenario.get("push_duration_s", 0.05))
        push_axis = str(self.scenario.get("push_axis", "y")).lower()
        axis_index = {"x": 0, "y": 1, "z": 2}.get(push_axis)
        if axis_index is None:
            raise ValueError("push_axis must be one of x, y, z")
        for _ in range(int(n_frames)):
            self.data.xfrc_applied[:] = 0.0
            if push_force and push_start <= float(self.data.time) < push_start + push_duration:
                self.data.xfrc_applied[self._torso_body_id, axis_index] = (
                    push_force * self._push_sign
                )
            mujoco.mj_step(self.model, self.data)
            generalized_power = float(np.dot(self.data.qfrc_actuator, self.data.qvel))
            self._positive_work_j += max(generalized_power, 0.0) * dt
            self._negative_work_j += max(-generalized_power, 0.0) * dt
            self._absolute_work_j += abs(generalized_power) * dt
            self._peak_power_w = max(self._peak_power_w, abs(generalized_power))
        # Humanoid-v4 relies on this post-constraint pass for contact-force
        # observations, matching Gymnasium's native MuJoCo stepping sequence.
        mujoco.mj_rnePostConstraint(self.model, self.data)

    def step(self, action):
        action_array = np.asarray(action, dtype=np.float64)
        self._action_abs_sum += float(np.mean(np.abs(action_array)))
        self._action_sq_sum += float(np.mean(np.square(action_array)))
        if self._last_action is not None:
            self._action_rate_sq_sum += float(np.mean(np.square(action_array - self._last_action)))
        self._last_action = action_array.copy()
        self._action_count += 1
        observation, reward, terminated, truncated, info = super().step(action)
        self._x_positions.append(float(self.data.qpos[0]))
        self._y_positions.append(float(self.data.qpos[1]))
        return observation, reward, terminated, truncated, info

    def get_episode_metrics(self) -> dict[str, float]:
        x = np.asarray(self._x_positions, dtype=float)
        y = np.asarray(self._y_positions, dtype=float)
        dx = np.diff(x)
        dy = np.diff(y)
        initial_x = float(x[0])
        final_x = float(x[-1])
        max_forward = max(0.0, float(np.max(x) - initial_x))
        horizontal_path = float(np.hypot(dx, dy).sum())
        forward_path = float(np.maximum(dx, 0.0).sum())
        steps = max(0, len(x) - 1)
        duration_s = steps * float(self.dt)
        total_mass = float(np.sum(self.model.body_mass[1:]))
        cot = (
            self._positive_work_j / (total_mass * 9.81 * horizontal_path)
            if horizontal_path > 0 else float("nan")
        )
        return {
            "episode_length_steps": int(steps),
            "episode_duration_s": float(duration_s),
            "initial_x_m": initial_x,
            "final_x_m": final_x,
            "net_forward_displacement_m": float(final_x - initial_x),
            "max_forward_displacement_m": float(max_forward),
            "forward_path_length_m": forward_path,
            "horizontal_path_length_m": horizontal_path,
            "mean_forward_speed_m_s": float((final_x - initial_x) / duration_s) if duration_s > 0 else 0.0,
            "max_lateral_deviation_m": float(np.max(np.abs(y - y[0]))),
            "positive_mechanical_work_j": float(self._positive_work_j),
            "negative_mechanical_work_j": float(self._negative_work_j),
            "absolute_mechanical_work_j": float(self._absolute_work_j),
            "cost_of_transport": float(cot),
            "mean_absolute_mechanical_power_w": float(self._absolute_work_j / duration_s) if duration_s > 0 else 0.0,
            "peak_absolute_mechanical_power_w": float(self._peak_power_w),
            "mean_absolute_action": float(self._action_abs_sum / self._action_count) if self._action_count else 0.0,
            "rms_action": float(np.sqrt(self._action_sq_sum / self._action_count)) if self._action_count else 0.0,
            "rms_action_rate": float(np.sqrt(self._action_rate_sq_sum / max(1, self._action_count - 1))),
            "total_robot_mass_kg": total_mass,
        }


def make_env(scenario: dict, max_episode_steps: int = 1000):
    env = InstrumentedHumanoidEnv(scenario=scenario)
    return TimeLimit(env, max_episode_steps=int(max_episode_steps))
