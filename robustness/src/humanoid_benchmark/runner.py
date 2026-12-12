"""Run paired PPO/SAC experiments with alternating algorithm order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "sac"], default=["ppo", "sac"])
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--checkpoint-episodes", type=int, default=None)
    parser.add_argument("--final-episodes", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    import json
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds is not None else config["training_seeds"]
    algorithms = list(args.algorithms)
    failures = []
    for seed_index, seed in enumerate(seeds):
        order = algorithms if seed_index % 2 == 0 else list(reversed(algorithms))
        for algorithm in order:
            command = [
                sys.executable, "-m", "humanoid_benchmark.training_cli",
                "--algorithm", algorithm, "--seed", str(seed),
                "--config", args.config, "--output-dir", args.output_dir,
            ]
            optional = {
                "--timesteps": args.timesteps, "--eval-freq": args.eval_freq,
                "--checkpoint-episodes": args.checkpoint_episodes,
                "--final-episodes": args.final_episodes, "--device": args.device,
            }
            for flag, value in optional.items():
                if value is not None:
                    command.extend([flag, str(value)])
            print("\nRunning:", " ".join(command), flush=True)
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                failures.append({"algorithm": algorithm.upper(), "seed": seed, "returncode": result.returncode})
    if failures:
        print("Failed runs:", failures, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
