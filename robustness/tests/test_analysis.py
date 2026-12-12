import pandas as pd

from humanoid_benchmark.analysis import _paired_tests


def test_primary_survival_outcome_is_not_holm_adjusted_with_secondary_metrics():
    rows = []
    for seed in range(4):
        for algorithm, shift in [("PPO", 0.0), ("SAC", 10.0)]:
            rows.append({
                "algorithm": algorithm,
                "training_seed": seed,
                "scenario": "nominal",
                "survived_horizon": 0.5 + 0.1 * (algorithm == "SAC"),
                "episode_reward": 100.0 + shift + seed,
            })
    result = _paired_tests(pd.DataFrame(rows))
    primary = result[result.metric == "survived_horizon"].iloc[0]
    secondary = result[result.metric == "episode_reward"].iloc[0]
    assert primary.outcome_role == "primary"
    assert primary.p_value_adjustment == "unadjusted prespecified primary outcome"
    assert primary.adjusted_p_value == primary.exact_p_value_two_sided
    assert secondary.outcome_role == "secondary"
    assert secondary.p_value_adjustment == "Holm across secondary outcomes within scenario"
