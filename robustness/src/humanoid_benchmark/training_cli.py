"""Command-line interface for one training run."""

from __future__ import annotations

import argparse
from .training import train_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "sac"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", default="configs/benchmark.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--device", default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--checkpoint-episodes", type=int, default=None)
    parser.add_argument("--final-episodes", type=int, default=None)
    args = parser.parse_args()
    train_one(
        algorithm=args.algorithm, seed=args.seed, config_path=args.config,
        output_dir=args.output_dir, device=args.device, timesteps=args.timesteps,
        eval_freq=args.eval_freq, checkpoint_episodes=args.checkpoint_episodes,
        final_episodes=args.final_episodes,
    )


if __name__ == "__main__":
    main()
