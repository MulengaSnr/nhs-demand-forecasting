"""Tests for the metrics. The numbers are small enough to check by hand."""

import numpy as np
import pytest

from nhs_forecast.evaluation.metrics import (
    coverage,
    interval_score,
    mase,
    seasonal_naive_scale,
)


# --- seasonal_naive_scale ---
def test_scale_averages_year_on_year_changes():
    # Season of 2: |13 - 10| = 3, |19 - 20| = 1, |18 - 13| = 5. Mean = 3.
    assert seasonal_naive_scale([10, 20, 13, 19, 18], season=2) == pytest.approx(3)


def test_scale_uses_a_12_month_season_by_default():
    history = [100] * 12 + [106] * 12
    assert seasonal_naive_scale(history) == pytest.approx(6)


def test_scale_needs_more_than_one_season():
    with pytest.raises(ValueError):
        seasonal_naive_scale(range(12))


def test_scale_refuses_a_series_that_repeats_exactly():
    with pytest.raises(ValueError):
        seasonal_naive_scale([5] * 24)


# --- mase ---
def test_mase_with_one_scale():
    # Errors 10 and 20, scale 10: (1 + 2) / 2
    assert mase([100, 100], [110, 80], 10) == pytest.approx(1.5)


def test_mase_divides_before_averaging():
    # 10/10 = 1 and 20/40 = 0.5. Dividing the means instead would give 0.6.
    assert mase([100, 100], [110, 80], [10, 40]) == pytest.approx(0.75)


def test_mase_of_a_perfect_forecast_is_zero():
    assert mase([3, 4], [3, 4], 2) == 0


# --- coverage ---
def test_coverage_counts_both_kinds_of_miss():
    # Inside, below, above, inside.
    actual, lower, upper = [5, 1, 9, 6], [4, 4, 4, 4], [8, 8, 8, 8]
    assert coverage(actual, lower, upper) == pytest.approx(0.5)


def test_coverage_includes_the_bounds():
    assert coverage([4, 8], [4, 4], [8, 8]) == 1


# --- interval_score ---
def test_interval_score_inside_is_the_width():
    assert interval_score([5], [0], [10], level=80) == pytest.approx(10)


def test_interval_score_penalises_a_low_miss():
    # 80%: alpha = 0.2, so 2 / alpha = 10. Width 10 + 10 * (0 - -3) = 40.
    assert interval_score([-3], [0], [10], level=80) == pytest.approx(40)


def test_interval_score_penalises_a_high_miss_more_at_95():
    # 95%: alpha = 0.05, so 2 / alpha = 40. Width 10 + 40 * (12 - 10) = 90.
    assert interval_score([12], [0], [10], level=95) == pytest.approx(90)


def test_interval_score_scales_each_forecast_before_averaging():
    # Scores 10 and 40, scales 10 and 20: (1 + 2) / 2.
    score = interval_score([5, -3], [0, 0], [10, 10], level=80, scale=[10, 20])
    assert score == pytest.approx(1.5)


# --- all of them ---
@pytest.mark.parametrize(
    "value",
    [
        lambda: seasonal_naive_scale([10, 20, 13], season=2),
        lambda: mase(np.array([1, 2]), np.array([2, 2]), 1),
        lambda: coverage(np.array([1, 2]), np.array([0, 0]), np.array([3, 3])),
        lambda: interval_score(np.array([1]), np.array([0]), np.array([3]), 80),
    ],
)
def test_metrics_return_one_number(value):
    assert np.ndim(value()) == 0
