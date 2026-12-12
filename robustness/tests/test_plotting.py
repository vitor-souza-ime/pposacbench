import pandas as pd

from humanoid_benchmark.plotting import plot_robustness_degradation


def test_robustness_degradation_plot_is_generated(tmp_path):
    rows = []
    for algorithm in ["PPO", "SAC"]:
        for seed in [0, 1, 2]:
            for scenario, reward in [("nominal", 100.0), ("low_friction", 60.0 if algorithm == "PPO" else 80.0)]:
                rows.append({
                    "algorithm": algorithm, "training_seed": seed,
                    "scenario": scenario, "episode_reward": reward + seed,
                })
    plot_robustness_degradation(pd.DataFrame(rows), tmp_path)
    assert (tmp_path / "fig06_robustness_degradation.png").exists()
