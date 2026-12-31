"""the figures ``time_to_first_result.png`` and ``fastest_method.png`` in ``docs/_static/`` depend on interpolated durations"""

import numpy as np

from tests.helpers import interpolate_durations

DURATIONS = {100: 4.0, 1: 1.0, 10: 2.0}  # not sorted


def test_measured_and_interpolated_durations():
    num_points = np.array([1, 10, 10**1.5, 100])
    expected = [1.0, 2.0, 8.0**0.5, 4.0]
    np.testing.assert_allclose(interpolate_durations(DURATIONS, num_points), expected)


def test_extrapolation_with_the_same_time_per_point():
    num_points = np.array([200, 10_000])
    expected = [8.0, 400.0]
    np.testing.assert_allclose(interpolate_durations(DURATIONS, num_points), expected)
