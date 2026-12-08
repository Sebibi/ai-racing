import numpy as np

from ai_racing.rendering.speed_colors import SpeedScale


def test_speed_colors_share_the_run_range_and_clip_to_palette() -> None:
    scale = SpeedScale.from_speeds(np.array([20, 30, 100]), np.array([10, 60, 80]))

    assert (scale.minimum, scale.maximum) == (10, 100)
    np.testing.assert_array_equal(scale.indices(np.array([0, 10, 55, 100, 120]), 5), [0, 0, 2, 4, 4])


def test_near_constant_speed_uses_a_stable_palette_range() -> None:
    speeds = np.array([18.0, 18.01, 17.98])
    scale = SpeedScale.from_speeds(speeds, np.array([18.0]))

    assert scale.minimum == 0
    np.testing.assert_array_equal(scale.indices(speeds, 32), [31, 31, 31])
