import numpy as np
import pytest

from humanoid_benchmark.statistics import (
    bootstrap_mean_ci, cohens_dz, exact_paired_permutation_test, holm_adjust,
)


def test_bootstrap_interval_for_constant_data():
    lo, hi = bootstrap_mean_ci([4, 4, 4, 4])
    assert lo == pytest.approx(4)
    assert hi == pytest.approx(4)


def test_exact_sign_flip_detects_consistent_positive_difference():
    p = exact_paired_permutation_test([1, 1, 1, 1], alternative="two-sided")
    assert p == pytest.approx(0.125)


def test_cohens_dz():
    assert cohens_dz([1, 2, 3]) == pytest.approx(2.0)


def test_holm_adjustment_is_monotonic_and_bounded():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert np.all(adjusted >= np.array([0.01, 0.04, 0.03]))
    assert np.all(adjusted <= 1.0)
    assert adjusted[0] == pytest.approx(0.03)
