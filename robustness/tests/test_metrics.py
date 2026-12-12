import math
import numpy as np
import pytest

from humanoid_benchmark.metrics import (
    energy_metrics, episode_success, horizontal_path_length,
    maximum_forward_displacement,
)


def test_maximum_forward_displacement_uses_episode_origin():
    assert maximum_forward_displacement(2.0, [2.1, 2.8, 2.4]) == pytest.approx(0.8)


def test_maximum_forward_displacement_never_reports_negative_progress():
    assert maximum_forward_displacement(2.0, [1.9, 1.8]) == 0.0


def test_horizontal_path_length():
    assert horizontal_path_length([0, 3, 3], [0, 0, 4]) == pytest.approx(7.0)


def test_energy_integration_and_cost_of_transport():
    result = energy_metrics([10.0, -5.0, 20.0], dt_s=0.1, total_mass_kg=10.0, horizontal_distance_m=2.0)
    assert result["positive_mechanical_work_j"] == pytest.approx(3.0)
    assert result["negative_mechanical_work_j"] == pytest.approx(0.5)
    assert result["absolute_mechanical_work_j"] == pytest.approx(3.5)
    assert result["cost_of_transport"] == pytest.approx(3.0 / (10 * 9.81 * 2))


def test_energy_without_progress_has_undefined_cot():
    result = energy_metrics([2.0], dt_s=0.1, total_mass_kg=10.0, horizontal_distance_m=0.0)
    assert math.isnan(result["cost_of_transport"])


def test_survival_requires_time_limit_truncation():
    assert episode_success(False, True)
    assert not episode_success(True, False)
    assert not episode_success(False, False)
