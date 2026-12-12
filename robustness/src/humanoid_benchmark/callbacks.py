"""Stable-Baselines3 callback for periodic, episode-level evaluation."""

from __future__ import annotations

import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from .evaluation import append_records, evaluate_episodes


class PeriodicEvaluationCallback(BaseCallback):
    def __init__(
        self, *, algorithm: str, training_seed: int, output_csv: str | Path,
        scenario: dict, eval_freq: int, n_eval_episodes: int,
        eval_seed_base: int, max_episode_steps: int, verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.algorithm = algorithm.upper()
        self.training_seed = int(training_seed)
        self.output_csv = Path(output_csv)
        self.scenario = scenario
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_seed_base = int(eval_seed_base)
        self.max_episode_steps = int(max_episode_steps)
        self.evaluation_seconds = 0.0
        self.next_eval = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            started = time.perf_counter()
            records = evaluate_episodes(
                self.model,
                algorithm=self.algorithm,
                training_seed=self.training_seed,
                checkpoint_timesteps=self.num_timesteps,
                scenario=self.scenario,
                n_episodes=self.n_eval_episodes,
                eval_seed_base=self.eval_seed_base,
                max_episode_steps=self.max_episode_steps,
            )
            append_records(self.output_csv, records)
            elapsed = time.perf_counter() - started
            self.evaluation_seconds += elapsed
            if self.verbose:
                mean_reward = sum(r["episode_reward"] for r in records) / len(records)
                print(f"[{self.algorithm}] {self.num_timesteps:,} steps; nominal mean reward={mean_reward:.2f}; evaluation={elapsed:.1f}s")
            self.next_eval += self.eval_freq
        return True
