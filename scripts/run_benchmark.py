"""Run paired-seed PPO/SAC experiments sequentially."""
from __future__ import annotations
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "sac"], default=["ppo", "sac"])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--checkpoint-eval-episodes", type=int, default=5)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="results/replicated")
    args = parser.parse_args()
    failures = []
    for seed in args.seeds:
        for algorithm in args.algorithms:
            command = [sys.executable, "-m", "pposacbench.train",
                       "--algorithm", algorithm, "--seed", str(seed),
                       "--timesteps", str(args.timesteps), "--eval-freq", str(args.eval_freq),
                       "--checkpoint-eval-episodes", str(args.checkpoint_eval_episodes),
                       "--final-eval-episodes", str(args.final_eval_episodes),
                       "--device", args.device, "--output-dir", args.output_dir]
            print("Running:", " ".join(command), flush=True)
            result = subprocess.run(command, check=False)
            if result.returncode:
                failures.append({"algorithm": algorithm.upper(), "seed": seed, "returncode": result.returncode})
    if failures:
        print("Failed runs:", failures, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
