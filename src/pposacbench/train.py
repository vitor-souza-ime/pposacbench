"""Train one PPO/SAC run and preserve episode-level results and metadata."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.utils import set_random_seed

from . import __version__
from .callbacks import PeriodicEvaluationCallback
from .config import (
    ACTIVATION_NAME, DEFAULT_CHECKPOINT_EVAL_EPISODES, DEFAULT_EVAL_FREQ,
    DEFAULT_FINAL_EVAL_EPISODES, DEFAULT_TIMESTEPS, ENV_ID, EVAL_SEED_BASE,
    HIDDEN_LAYERS, PPO_PARAMETERS, SAC_PARAMETERS,
)
from .evaluation import append_records, evaluate_policy_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "sac"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--eval-freq", type=int, default=DEFAULT_EVAL_FREQ)
    parser.add_argument("--checkpoint-eval-episodes", type=int, default=DEFAULT_CHECKPOINT_EVAL_EPISODES)
    parser.add_argument("--final-eval-episodes", type=int, default=DEFAULT_FINAL_EVAL_EPISODES)
    parser.add_argument("--eval-seed-base", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="results/replicated")
    return parser.parse_args()


def build_model(algorithm: str, env, seed: int, device: str):
    if algorithm == "ppo":
        policy_kwargs = {
            "net_arch": {"pi": list(HIDDEN_LAYERS), "vf": list(HIDDEN_LAYERS)},
            "activation_fn": torch.nn.Tanh,
        }
        return PPO("MlpPolicy", env, seed=seed, device=device, verbose=1,
                   policy_kwargs=policy_kwargs, **PPO_PARAMETERS)
    if algorithm == "sac":
        policy_kwargs = {
            "net_arch": {"pi": list(HIDDEN_LAYERS), "qf": list(HIDDEN_LAYERS)},
            "activation_fn": torch.nn.Tanh,
        }
        return SAC("MlpPolicy", env, seed=seed, device=device, verbose=1,
                   policy_kwargs=policy_kwargs, **SAC_PARAMETERS)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def main() -> None:
    args = parse_args()
    algorithm = args.algorithm.upper()
    if min(args.timesteps, args.eval_freq, args.checkpoint_eval_episodes, args.final_eval_episodes) <= 0:
        raise SystemExit("timesteps, evaluation frequency, and episode counts must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    set_random_seed(args.seed)
    torch.set_num_threads(1)

    run_dir = Path(args.output_dir) / algorithm.lower() / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_csv = run_dir / "evaluation_checkpoints.csv"
    final_csv = run_dir / "evaluation_final.csv"
    metadata_path = run_dir / "metadata.json"
    if checkpoint_csv.exists() or final_csv.exists() or metadata_path.exists():
        raise SystemExit(f"Refusing to overwrite existing run: {run_dir}")

    train_env = gym.make(ENV_ID)
    train_env.reset(seed=args.seed)
    train_env.action_space.seed(args.seed)
    metadata = {
        "status": "running", "algorithm": algorithm, "training_seed": args.seed,
        "environment": ENV_ID,
        "observation_shape": list(train_env.observation_space.shape),
        "action_shape": list(train_env.action_space.shape),
        "max_episode_steps": getattr(train_env.spec, "max_episode_steps", None),
        "total_timesteps": args.timesteps,
        "eval_frequency_timesteps": args.eval_freq,
        "checkpoint_eval_episodes": args.checkpoint_eval_episodes,
        "final_eval_episodes": args.final_eval_episodes,
        "evaluation_seed_base": args.eval_seed_base,
        "evaluation_seed_rule": "eval_seed_base + episode_index; common across algorithms and checkpoints",
        "device_requested": args.device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "hidden_layers": list(HIDDEN_LAYERS), "activation": ACTIVATION_NAME,
        "ppo_parameters": PPO_PARAMETERS, "sac_parameters": SAC_PARAMETERS,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "cpu_processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "numpy_version": np.__version__, "torch_version": torch.__version__,
        "gymnasium_version": gym.__version__,
        "stable_baselines3_version": stable_baselines3.__version__,
        "pposacbench_version": __version__,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    model = None
    learn_elapsed = 0.0
    callback = None
    run_start = time.perf_counter()
    try:
        model = build_model(args.algorithm, train_env, args.seed, args.device)
        metadata["device_actual"] = str(model.device)
        callback = PeriodicEvaluationCallback(
            algorithm=algorithm, training_seed=args.seed,
            output_csv=checkpoint_csv, eval_freq=args.eval_freq,
            n_eval_episodes=args.checkpoint_eval_episodes,
            eval_seed_base=args.eval_seed_base, verbose=1,
        )
        start = time.perf_counter()
        model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
        learn_elapsed = time.perf_counter() - start
        checkpoint_eval_seconds = callback.evaluation_seconds
        model_path = run_dir / "model"
        model.save(str(model_path))
        eval_start = time.perf_counter()
        final_records = evaluate_policy_episodes(
            model, algorithm=algorithm, training_seed=args.seed,
            checkpoint_timesteps=int(model.num_timesteps),
            n_episodes=args.final_eval_episodes,
            eval_seed_base=args.eval_seed_base,
        )
        final_eval_seconds = time.perf_counter() - eval_start
        append_records(final_csv, final_records)
        train_excluding_eval = max(0.0, learn_elapsed - checkpoint_eval_seconds)
        metadata.update({
            "status": "completed",
            "learn_call_wall_clock_seconds_including_checkpoint_evaluations": learn_elapsed,
            "checkpoint_evaluation_seconds": checkpoint_eval_seconds,
            "estimated_training_seconds_excluding_checkpoint_evaluations": train_excluding_eval,
            "estimated_training_minutes_excluding_checkpoint_evaluations": train_excluding_eval / 60.0,
            "final_evaluation_seconds": final_eval_seconds,
            "total_run_wall_clock_seconds": time.perf_counter() - run_start,
            "model_path": str(model_path),
            "actual_timesteps": int(model.num_timesteps),
        })
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Completed {algorithm} seed={args.seed}: {run_dir}")
    except Exception as exc:
        metadata.update({
            "status": "failed", "error_type": type(exc).__name__,
            "error_message": str(exc),
            "learn_call_wall_clock_seconds_before_failure": learn_elapsed,
            "total_run_wall_clock_seconds": time.perf_counter() - run_start,
        })
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        raise
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
