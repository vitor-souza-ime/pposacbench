"""Periodic evaluation callback with explicit evaluation-time accounting."""
from __future__ import annotations

from pathlib import Path
import time
from stable_baselines3.common.callbacks import BaseCallback
from .evaluation import append_records, evaluate_policy_episodes


class PeriodicEvaluationCallback(BaseCallback):
    def __init__(self, *, algorithm: str, training_seed: int, output_csv: str | Path,
                 eval_freq: int, n_eval_episodes: int, eval_seed_base: int,
                 verbose: int = 0):
        super().__init__(verbose=verbose)
        self.algorithm = algorithm.upper()
        self.training_seed = int(training_seed)
        self.output_csv = Path(output_csv)
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_seed_base = int(eval_seed_base)
        self.next_eval = self.eval_freq
        self.evaluation_seconds = 0.0

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            start = time.perf_counter()
            records = evaluate_policy_episodes(
                self.model, algorithm=self.algorithm,
                training_seed=self.training_seed,
                checkpoint_timesteps=self.num_timesteps,
                n_episodes=self.n_eval_episodes,
                eval_seed_base=self.eval_seed_base,
            )
            self.evaluation_seconds += time.perf_counter() - start
            append_records(self.output_csv, records)
            if self.verbose:
                mean_reward = sum(r["episode_reward"] for r in records) / len(records)
                print(f"[{self.algorithm}] step={self.num_timesteps} mean_return={mean_reward:.2f}")
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.eval_freq
        return True
