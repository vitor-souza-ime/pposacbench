"""Run the complete paired-seed PPO/SAC benchmark sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "sac"], default=["ppo", "sac"])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    failures = []
    for seed in args.seeds:
        for algorithm in args.algorithms:
            command = [sys.executable, "-m", "pposacbench.train", "--algorithm", algorithm, "--seed", str(seed), "--timesteps", str(args.timesteps), "--device", args.device]
            print("Running:", " ".join(command), flush=True)
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                failures.append({"algorithm": algorithm.upper(), "seed": seed, "returncode": result.returncode})
    if failures:
        print("Failed runs:", failures, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
