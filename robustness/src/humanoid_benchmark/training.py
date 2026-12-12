"""Train a single PPO or SAC policy and preserve complete run metadata."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import psutil
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from . import __version__
from .callbacks import PeriodicEvaluationCallback
from .config import load_config
from .environment import make_env
from .evaluation import append_records, evaluate_episodes


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _hardware_metadata() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 3),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_device_memory_gb": (round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3) if torch.cuda.is_available() else None),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gymnasium_version": gym.__version__,
        "mujoco_version": __import__("mujoco").__version__,
        "stable_baselines3_version": __import__("stable_baselines3").__version__,
        "numpy_version": np.__version__,
        "benchmark_software_version": __version__,
    }


def _seed_everything(seed: int, n_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_random_seed(seed)
    torch.set_num_threads(int(n_threads))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(algorithm: str, env, seed: int, config: dict, device: str):
    algorithm = algorithm.lower()
    hidden = list(config["hidden_layers"])
    policy_kwargs = {"activation_fn": torch.nn.Tanh}
    if algorithm == "ppo":
        policy_kwargs["net_arch"] = {"pi": hidden, "vf": hidden}
        policy_kwargs["ortho_init"] = False
        return PPO(
            "MlpPolicy", env, seed=seed, device=device, verbose=1,
            policy_kwargs=policy_kwargs, **config["ppo"],
        )
    if algorithm == "sac":
        policy_kwargs["net_arch"] = {"pi": hidden, "qf": hidden}
        return SAC(
            "MlpPolicy", env, seed=seed, device=device, verbose=1,
            policy_kwargs=policy_kwargs, **config["sac"],
        )
    raise ValueError("algorithm must be 'ppo' or 'sac'")


def train_one(
    *, algorithm: str, seed: int, config_path: str | Path,
    output_dir: str | Path, device: str | None = None,
    timesteps: int | None = None, eval_freq: int | None = None,
    checkpoint_episodes: int | None = None, final_episodes: int | None = None,
) -> Path:
    config = load_config(config_path)
    algorithm = algorithm.lower()
    if algorithm not in {"ppo", "sac"}:
        raise ValueError("algorithm must be 'ppo' or 'sac'")
    total_timesteps = int(timesteps or config["total_timesteps"])
    eval_frequency = int(eval_freq or config["evaluation_frequency_timesteps"])
    checkpoint_episodes = int(checkpoint_episodes or config["checkpoint_evaluation_episodes"])
    final_episodes = int(final_episodes or config["final_evaluation_episodes"])
    if total_timesteps <= 0 or eval_frequency <= 0 or checkpoint_episodes <= 0 or final_episodes <= 0:
        raise ValueError("timesteps, evaluation frequency, and episode counts must be positive")
    if algorithm == "ppo" and total_timesteps % int(config["ppo"]["n_steps"]) != 0:
        raise ValueError("PPO total_timesteps must be divisible by n_steps")

    _seed_everything(seed, config.get("torch_num_threads", 1))
    selected_device = device or config["device"]
    run_dir = Path(output_dir) / algorithm / f"seed_{seed:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {run_dir}")

    nominal = next(s for s in config["scenarios"] if s["name"] == "nominal")
    train_env = DummyVecEnv([lambda: make_env(nominal, config["max_episode_steps"])])
    train_env.seed(seed)
    metadata: dict[str, Any] = {
        "status": "running", "algorithm": algorithm.upper(), "training_seed": int(seed),
        "environment": config["environment"], "max_episode_steps": config["max_episode_steps"],
        "total_timesteps_requested": total_timesteps,
        "evaluation_frequency_timesteps": eval_frequency,
        "checkpoint_evaluation_episodes": checkpoint_episodes,
        "final_evaluation_episodes_per_scenario": final_episodes,
        "evaluation_seed_base": config["evaluation_seed_base"],
        "device_requested": selected_device,
        "hidden_layers": config["hidden_layers"], "activation": config["activation"],
        "scenario_definitions": config["scenarios"],
        "algorithm_hyperparameters": config[algorithm],
        "hardware_software": _hardware_metadata(),
        "git_commit": _git_commit(),
        "config_snapshot": config,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    model = None
    try:
        model = build_model(algorithm, train_env, seed, config, selected_device)
        raw_env = train_env.envs[0].unwrapped
        metadata["device_actual"] = str(model.device)
        metadata["policy_trainable_parameters"] = int(sum(p.numel() for p in model.policy.parameters() if p.requires_grad))
        metadata["environment_dimensions"] = {
            "observation_shape": list(train_env.observation_space.shape),
            "action_shape": list(train_env.action_space.shape),
            "nq": int(raw_env.model.nq), "nv": int(raw_env.model.nv), "nu": int(raw_env.model.nu),
            "mujoco_timestep_s": float(raw_env.model.opt.timestep),
            "frame_skip": int(raw_env.frame_skip), "control_timestep_s": float(raw_env.dt),
            "nominal_total_body_mass_kg": float(np.sum(raw_env.model.body_mass[1:])),
            "reset_noise_scale": float(raw_env._reset_noise_scale),
        }
        callback = PeriodicEvaluationCallback(
            algorithm=algorithm, training_seed=seed,
            output_csv=run_dir / "evaluation_checkpoints.csv",
            scenario=nominal, eval_freq=eval_frequency,
            n_eval_episodes=checkpoint_episodes,
            eval_seed_base=int(config["evaluation_seed_base"]),
            max_episode_steps=int(config["max_episode_steps"]), verbose=1,
        )
        learn_start = time.perf_counter()
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
        learn_elapsed = time.perf_counter() - learn_start
        model_path = run_dir / "model"
        model.save(str(model_path))
        final_records: list[dict] = []
        final_eval_seconds = 0.0
        for scenario in config["scenarios"]:
            started = time.perf_counter()
            scenario_records = evaluate_episodes(
                model, algorithm=algorithm, training_seed=seed,
                checkpoint_timesteps=int(model.num_timesteps), scenario=scenario,
                n_episodes=final_episodes,
                eval_seed_base=int(config["evaluation_seed_base"]),
                max_episode_steps=int(config["max_episode_steps"]),
            )
            final_eval_seconds += time.perf_counter() - started
            final_records.extend(scenario_records)
        append_records(run_dir / "evaluation_final.csv", final_records)
        training_only = max(0.0, learn_elapsed - callback.evaluation_seconds)
        metadata.update({
            "status": "completed", "actual_timesteps": int(model.num_timesteps),
            "learn_call_wall_clock_seconds_including_checkpoint_evaluations": learn_elapsed,
            "checkpoint_evaluation_seconds": callback.evaluation_seconds,
            "estimated_training_seconds_excluding_checkpoint_evaluations": training_only,
            "final_evaluation_seconds": final_eval_seconds,
            "model_file": "model.zip",
            "completed_scenarios": [s["name"] for s in config["scenarios"]],
        })
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Completed {algorithm.upper()} seed={seed}: {run_dir}")
        return run_dir
    except Exception as exc:
        metadata.update({"status": "failed", "error_type": type(exc).__name__, "error_message": str(exc)})
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        raise
    finally:
        train_env.close()
